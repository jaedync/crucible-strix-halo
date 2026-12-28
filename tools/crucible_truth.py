#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create or audit local independent KLD artifacts. This command never fetches weights or datasets."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.kld_reference import exclude
from tools.kld_reference.schema import bounded, contained, file_sha, parse, require
from tools.qualification import kld_gt, kld_inputs, kld_manifest as manifest, kld_metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan', help='Show counts, files and budgets without opening a pack.')
    plan.add_argument('--family', choices=[*manifest.VOCAB, 'all'], default='all')
    corpus = commands.add_parser('corpus', help='Generate source recipes for a native encoder.')
    corpus.add_argument('--family', choices=manifest.VOCAB, required=True)
    corpus.add_argument('--out', type=Path, required=True)
    corpus.add_argument('--seed', type=int, default=kld_metrics.SEED)
    corpus.add_argument('--pilot', action='store_true')
    check = commands.add_parser('exclude', help='Compare encoded cases with the actual calibration records.')
    check.add_argument('--corpus', type=Path, required=True)
    check.add_argument('--calibration-index', type=Path, required=True)
    check.add_argument('--tokenizer-sha256')
    check.add_argument('--pack-sha256')
    faults = commands.add_parser('verify-faults', help='Exercise all five disposable CPU controls.')
    faults.add_argument('--reference', type=Path, help='Check a synthetic control.f32 file or its folder.')
    faults.add_argument('--require-all-red', action='store_true', help='Require every control to fail (default).')
    verify = commands.add_parser('verify', help='Recompute a reviewed local bundle.')
    verify.add_argument('--family', choices=manifest.VOCAB, required=True)
    verify.add_argument('--root', '--kld-ground-truth-dir', type=Path, required=True)
    verify.add_argument('--lock', '--kld-lock', type=Path, default=manifest.LOCK)
    verify.add_argument('--pack', help='Select the locked pack by SHA-256, or use the unique family entry.')
    verify.add_argument('--published', action='store_true', help='Require the repository release lock.')
    scope = verify.add_mutually_exclusive_group(required=True)
    scope.add_argument('--full', action='store_true')
    scope.add_argument('--compact', action='store_true')
    return p


def exclusion(args):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    root = args.corpus
    try:
        secret = os.environ.get('KLD_EXCLUSION_KEY_HEX')
        if not secret or not args.pack_sha256 or not args.tokenizer_sha256:
            return dict(status=exclude.UNVERIFIED)
        key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(secret))
        info = parse(bounded(contained(root, 'corpus.json')))
        family = info['family']
        files = {name: dict(sha256=file_sha(contained(root, name))) for name in ('cases.jsonl', 'ids.u32')}
        require(info['mode'] == 'encoded' and info['ids_sha256'] == files['ids.u32']['sha256']
                and info['cases_sha256'] == files['cases.jsonl']['sha256'], 'Unverified corpus')
        cases = kld_inputs.read_cases(root, family, manifest.VOCAB[family], files)
        records = [dict(ids=part.tolist(), images=[im['sha256'] for im in c['image_specs']],
                        text=' '.join(str(m['content']) for m in c['messages'])+' '+c['continuation'])
                   for c, part in cases]
    except (OSError, ValueError, TypeError, KeyError):
        return dict(status=exclude.UNVERIFIED)
    sources = (s for case, _ in cases for s in exclude.source_texts(case))
    return exclude.exclude(records, args.calibration_index, key, sources=sources, corpus_id=manifest.corpus_id(files),
                           tokenizer_sha256=args.tokenizer_sha256, pack_sha256=args.pack_sha256)


def dispatch(args):
    if args.command == 'plan':
        families = manifest.VOCAB if args.family == 'all' else [args.family]
        return dict(families={name: kld_gt.plan(name) for name in families})
    if args.command == 'corpus':
        from tools.kld_reference.corpus import write_corpus
        return write_corpus(args.out, args.family, args.seed, pilot=args.pilot)
    if args.command == 'exclude':
        return exclusion(args)
    if args.command == 'verify-faults':
        from tools.kld_reference.freeze import verify_faults
        return dict(scope='synthetic_controls', failures=verify_faults(args.reference), release=False)
    from tools.qualification.kld_replay import verify
    scope = 'full' if args.full else 'compact_audit'
    pack = None if args.pack == args.family else args.pack
    bundle = manifest.load(args.root, args.lock, args.family, scope, pack)
    require(not args.published or bundle.approved, 'Published verification requires the repository lock')
    return verify(bundle, scope)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return int(not result.get('passed', True) or result.get('status') == exclude.UNVERIFIED)
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, RuntimeError,
            ImportError, subprocess.SubprocessError) as exc:
        print(f'{args.command} failed ({type(exc).__name__}). Check the local input files and scope.', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
