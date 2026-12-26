#!/usr/bin/env python3
"""Collect paired Crucible logprobs and verify every cold prefill and true decode position."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import statistics
import tempfile
from pathlib import Path

if __package__:
    from . import client, kld_wire, receipts
    from .kld_v3 import TEKKEN_PIN
else:
    import client
    import kld_wire
    import receipts
    from kld_v3 import TEKKEN_PIN

PAIRS = "kld_prefill_decode_1024.jsonl"
EXACT = "kld_exact_{}_prefill_decode_1024.jsonl"
DIVERGENT = "kld_exact_divergent_decode.jsonl"
IDS_PIN = "49e54a02e204682682b6dac70ab00c89542f38f8dc241df0e858d79593d9dd08"
V3_PIN = 'cc9ffb46e1317a712f81264382b448efbb36c166f3555715647e2cea2e412616'
DATASETS = {'v2': receipts.DATASET, 'v3': V3_PIN}
probe = kld_wire.probe
request = kld_wire.request
distribution = kld_wire.distribution
check_dist = kld_wire.check_dist
EPS = 1e-12


def positions(corpus='v2'):
    if corpus == 'v3':
        tokens = receipts.locked('kld_v3_ids.json', V3_PIN)
    else:
        tokens = receipts.locked('kld_ids.json', IDS_PIN)
    for index in range(256):
        for group, domain in enumerate(receipts.DOMAINS):
            vector = tokens[domain][index % 4] if corpus == 'v3' else tokens[domain]
            yield group * 256 + index, [1] + vector[:64 + 4 * index]


def token_map(path):
    if not path or hashlib.sha256(path.read_bytes()).hexdigest() != TEKKEN_PIN:
        raise ValueError("Supply the pinned Tekken v15 file with --tekken")
    vocab = receipts.read(path)
    offset = vocab["config"]["default_num_special_tokens"]
    result = {item["rank"]: item["token_str"] for item in vocab["special_tokens"]}
    for item in vocab["vocab"]:
        result[offset + item["rank"]] = base64.b64decode(item["token_bytes"]).decode(errors="replace")
    return result


def saved_rows(partial):
    if not partial.exists():
        return []
    # A newline commits one pair. Preserve an interrupted write separately before resuming.
    data = partial.read_bytes()
    if data and not data.endswith(b"\n"):
        completed = data.rfind(b"\n") + 1
        with tempfile.NamedTemporaryFile(dir=partial.parent, prefix="interrupted-", delete=False) as backup:
            backup.write(data[completed:])
        with partial.open("r+b") as output:
            output.truncate(completed)
    return list(records(partial))


def resume_rows(partial, meta):
    rows = saved_rows(partial)
    # Earlier paired collectors always supplied BOS and requested 20 strings.
    legacy = {'bos': 'explicit', 'auto_bos': False, 'top_logprobs': 20, 'protocol': 'paired'}
    if (rows and meta['dataset_sha256'] == receipts.DATASET and legacy.items() <= meta.items()
            and all(legacy.keys().isdisjoint(row) and 'document' not in row
                    and row.get('dataset_sha256') == receipts.DATASET for row in rows)):
        rows = [{**legacy, **row} for row in rows]
        if not all(meta.items() <= row.items() for row in rows):
            raise ValueError('Saved KLD rows do not match this collection')
        pending = None
        try:
            with tempfile.NamedTemporaryFile('w', dir=partial.parent, delete=False, encoding='utf-8') as updated:
                pending = Path(updated.name)
                for row in rows:
                    updated.write(json.dumps(row, allow_nan=False) + '\n')
            pending.replace(partial)
        except BaseException:
            if pending is not None:
                pending.unlink(missing_ok=True)
            raise
    return rows


def setup(api, tekken, exact, trunk, corpus, bos, width, rival_build):
    bos = bos or ('force' if corpus == 'v3' else 'explicit')
    if bos not in ('explicit', 'force') or (corpus == 'v3' and bos != 'force'):
        raise ValueError('Use --bos force for v3')
    if type(width) is not int or not 1 <= width <= 200 or (corpus == 'v2' and width != 20):
        raise ValueError('Use --corpus v3 for widths other than 20 (1..200)')
    if rival_build is not None and (not rival_build.strip() or exact or trunk or api.synthetic or corpus != 'v3'):
        raise ValueError('Use --rival-build only for a live v3 candidate without a trunk')
    build = rival_build or api.identity(exact=exact, stage='kld', trunk=trunk)
    vocab = {i: str(i) for i in range(width)} if api.synthetic else token_map(tekken)
    metadata = {'build_id': build, 'dataset_sha256': DATASETS[corpus], 'exact': exact, 'synthetic': api.synthetic,
                'bos': bos, 'auto_bos': probe(api) if bos == 'force' else False, 'top_logprobs': width,
                'protocol': 'openai' if rival_build else 'paired'}
    return metadata, vocab


def sample(api, prefix, key, vocab, reverse):
    opts = {'auto': key['auto_bos'], 'width': key['top_logprobs']}
    if reverse is not None:
        y0, prefill, decode = kld_wire.rival_pair(api, prefix, reverse, **opts)
        cache = {}
    else:
        y0, prefill = request(api, prefix, vocab, 0, **opts)
        # Condition the exact pass on the candidate token even if the argmax differs.
        _, decode = request(api, prefix + [key.get('conditioned_on', y0)], vocab, len(prefix), **opts)
        cache = {'decode_prompt_tokens': len(prefix) + 1, 'decode_cached_tokens': len(prefix)}
    return {**key, **cache, 'domain': receipts.DOMAINS[key['pos_id'] // 256], 'alignment_ok': True,
            'prompt_tokens': len(prefix), 'cached_tokens': 0, 'y0_token_id': y0,
            'prefill_top_logprobs': prefill, 'prefill_top1': max(prefill, key=prefill.get),
            'decode_top_logprobs': decode, 'decode_top1': max(decode, key=decode.get)}


def document(pid):
    return f'{receipts.DOMAINS[pid // 256]}-{pid % 4}'


def collect(api, directory, tekken, *, exact, trunk=None, corpus='v2', bos=None, width=20, rival_build=None):
    target = directory / (EXACT.format('bos') if exact else PAIRS)
    if target.exists():
        raise ValueError('Use a new directory for a new collection')
    meta, vocab = setup(api, tekken, exact, trunk, corpus, bos, width, rival_build)
    reverse = kld_wire.reverse_vocab(vocab) if rival_build else None
    directory.mkdir(parents=True, exist_ok=True)
    prior = load_pairs(directory / PAIRS, 'bos', paired=True) if exact else None
    if prior and signature(prior[0]) != signature(meta):
        raise ValueError('Match the candidate dataset and width')
    partial = target.with_suffix('.jsonl.partial')
    done = resume_rows(partial, meta)
    if len(done) > 1024:
        raise ValueError('Too many saved KLD rows')
    with partial.open('a', encoding='utf-8') as output:
        for index, (pid, prefix) in enumerate(positions(corpus)):
            key = dict(meta, pos_id=pid)
            if corpus == 'v3':
                key['document'] = document(pid)
            if exact:
                key['conditioned_on'] = prior[pid]['y0_token_id']
            if index < len(done):
                if not key.items() <= done[index].items():
                    raise ValueError('Saved KLD rows do not match this collection')
                continue
            row = sample(api, prefix, key, vocab if corpus == 'v2' else None, reverse)
            output.write(json.dumps(row, allow_nan=False) + '\n')
            output.flush()
    partial.replace(target)


def signature(row):
    return row.get('dataset_sha256', receipts.DATASET), row.get('top_logprobs', 20)


def records(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line, object_pairs_hook=receipts.unique)


def validate_v3(row, pid, mode, reference):
    if (mode != 'bos' or row.get('bos') != 'force' or type(row.get('auto_bos')) is not bool
            or row.get('document') != document(pid) or row.get('protocol') not in ('paired', 'openai')
            or (reference and row['protocol'] != 'paired') or row.get('exact') is not reference
            or not row.get('build_id') or type(row.get('synthetic')) is not bool
            or type(row.get('top_logprobs')) is not int):
        raise ValueError('Invalid v3 provenance')
    kld_wire.token_id(row['y0_token_id'])
    if reference:
        kld_wire.token_id(row.get('conditioned_on'))
    for phase in receipts.PHASES:
        table = row[phase + '_top_logprobs']
        check_dist(table, row['top_logprobs'])
        if any(str(kld_wire.token_id(int(key))) != key for key in table):
            raise ValueError('Expected canonical token IDs')


def load_pairs(path, mode, *, paired, reference=False):
    result = {}
    for row in records(path):
        pid = row["pos_id"]
        if type(pid) is not int or not 0 <= pid < 1024 or pid in result:
            raise ValueError("Invalid or duplicate position ID")
        counts = ('prompt_tokens', 'cached_tokens', 'decode_cached_tokens', 'decode_prompt_tokens', 'top_logprobs')
        if any(type(row[field]) is not int for field in counts if field in row):
            raise ValueError(f'Position {pid} requires integer token counts and width')
        length = 64 + (pid % 256) * 4 + int(mode == "bos")
        if (row["domain"] != receipts.DOMAINS[pid // 256] or row["alignment_ok"] is not True
                or row["prompt_tokens"] != length or type(row["y0_token_id"]) is not int):
            raise ValueError(f"Position {pid} does not match the dataset")
        dataset, width = signature(row)
        if dataset == V3_PIN:
            validate_v3(row, pid, mode, reference)
        elif dataset != receipts.DATASET or width != 20 or 'document' in row or row.get('protocol') == 'openai':
            raise ValueError('Wrong KLD dataset or width')
        if (not reference or dataset == V3_PIN) and row['cached_tokens'] != 0:
            raise ValueError(f"Position {pid} is not cold")
        replay = row["protocol"] == "paired" if dataset == V3_PIN else paired
        if replay and (row["decode_cached_tokens"] != length or row["decode_prompt_tokens"] != length + 1):
            raise ValueError(f"Position {pid} is not a one-token decode")
        if row.get("exact", reference) is not reference:
            raise ValueError("Wrong KLD role or dataset")
        result[pid] = row
    if len({(signature(r), r.get('bos'), r.get('auto_bos'), r.get('protocol'), r.get('synthetic'))
            for r in result.values()}) != 1:
        raise ValueError('Mixed KLD provenance')
    if len({row.get("build_id") for row in result.values()}) != 1:
        raise ValueError("Mixed builds in one KLD file")
    if len(result) != 1024:
        raise ValueError("Expected all 1,024 positions")
    return result


def kl(reference, candidate):
    # Preserve the v2 top-K plus tail estimator, including the missing-token floor.
    p = {k: math.exp(v) for k, v in reference.items()}
    q = {k: math.exp(v) for k, v in candidate.items()}
    p_tail = max(0.0, 1 - sum(p.values()))
    q_tail = max(EPS, 1 - sum(q.values()))
    floor = min(min(q.values()), q_tail)
    value = 0.0
    for key, mass in p.items():
        if mass:
            value += mass * math.log(mass / max(EPS, q.get(key, floor)))
    if p_tail > EPS:
        value += p_tail * math.log(p_tail / q_tail)
    return max(0.0, value)


def measure(reference, candidate, phase):
    key = phase + "_top_logprobs"
    ref, cand = reference.get(key), candidate.get(key)
    if not ref or not cand:
        raise ValueError(f"Missing {phase} probabilities")
    if signature(reference) != signature(candidate):
        raise ValueError('Mixed KLD datasets or widths')
    width = None if reference.get('dataset_sha256') == receipts.DATASET else reference.get('top_logprobs')
    check_dist(ref, width)
    check_dist(cand, width)
    return kl(ref, cand), math.exp(max(ref.values())), max(ref, key=ref.get) == max(cand, key=cand.get)


def summarize(points):
    values = sorted(p[0] for p in points)
    count = len(values)
    n = round(count * 0.05)
    fork = sorted(points, key=lambda p: p[1])[:n]
    return {"positions": count, "kl_positions": count, "kl_mean": round(statistics.mean(values), 6),
            "kl_p95": round(values[round(0.95 * (count - 1))], 6),
            "kl_p99": round(values[round(0.99 * (count - 1))], 6),
            "fork_bot05_n": n, "fork_bot05_kl_mean": round(statistics.mean(p[0] for p in fork), 6),
            "top1_agreement_pct": round(100 * sum(p[2] for p in points) / count, 2)}


def score(candidate, reference, mode="bos", *, paired=True):
    candidates = load_pairs(candidate, mode, paired=paired)
    base = load_pairs(reference / EXACT.format(mode), mode, paired=False, reference=True)
    variants = {}
    dataset, width = signature(candidates[0])
    if dataset == receipts.DATASET and (reference / DIVERGENT).exists():
        for row in records(reference / DIVERGENT):
            key = row["bos_mode"], row["pos_id"], row["y0_token_id"]
            if key in variants:
                raise ValueError("Duplicate divergent reference")
            variants[key] = row
    points = {phase: [] for phase in receipts.PHASES}
    divergent = 0
    for pid in range(1024):
        cand, ref = candidates[pid], base[pid]
        points["prefill"].append(measure(ref, cand, "prefill"))
        token = cand["y0_token_id"]
        divergent += token != ref["y0_token_id"]
        if token != ref.get("conditioned_on", ref["y0_token_id"]):
            ref = variants.get((mode, pid, token))
            if not ref:
                raise ValueError(f"Missing divergent reference at position {pid}")
        points["decode"].append(measure(ref, cand, "decode"))
    synthetic = any(row.get("synthetic") for rows in (base, candidates) for row in rows.values())
    result = {"dataset_sha256": dataset, "synthetic": synthetic, "top_logprobs": width,
              "bos": candidates[0].get('bos', mode), "auto_bos": candidates[0].get('auto_bos'),
              "reference_auto_bos": base[0].get('auto_bos'),
              "build_id": candidates[0].get("build_id"), "reference_id": base[0].get("build_id")}
    for phase, table in receipts.PHASES.items():
        domains = {d: summarize(points[phase][i*256:(i+1)*256]) for i, d in enumerate(receipts.DOMAINS)}
        stats = {"bos_mode": mode, "overall": summarize(points[phase]), "by_domain": domains}
        if phase == "decode":
            stats.update(agreed_y0_positions=1024-divergent, divergent_y0_scored=divergent, divergent_y0_missing=0)
        label = 'rival' if candidates[0].get('protocol') == 'openai' else 'crucible'
        result[table] = {label: stats}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    for task in ("candidate", "exact", "verify"):
        sub = tasks.add_parser(task)
        sub.add_argument("directory", type=Path)
        if task != "verify":
            client.options(sub)
            sub.add_argument('--corpus', choices=('v2', 'v3'), default='v2')
            sub.add_argument('--bos', choices=('explicit', 'force'))
            sub.add_argument('--top-logprobs', type=int, default=20)
            if task == 'candidate':
                sub.add_argument('--rival-build', help='OpenAI completion server build ID (v3 only)')
            sub.add_argument("--tekken", type=Path)
            sub.add_argument("--trunk-sha256", help="digest of the active trunk weights")
        else:
            sub.add_argument("--reference", type=Path)
    args = parser.parse_args()
    directory = args.directory
    try:
        if args.task == "verify":
            result = score(directory / PAIRS, args.reference or directory)
            output = directory / "post_analysis_summary.json"
            if output.exists():
                raise ValueError("Keep the existing summary. Verify a copy in a new directory")
            receipts.write(output, result)
        else:
            collect(client.connect(args), directory, args.tekken, exact=args.task == "exact", trunk=args.trunk_sha256,
                    corpus=args.corpus, bos=args.bos, width=args.top_logprobs, rival_build=getattr(args, "rival_build", None))
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
