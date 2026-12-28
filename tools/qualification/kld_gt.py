# SPDX-License-Identifier: Apache-2.0
"""Optional independent KLD. Never run this battery on the shared native server."""
import argparse
import hashlib
import math
import os
from pathlib import Path

from .runtime import KLD_GT, environment
from .wire import WIRE_ERRORS, require

DEFAULT_TIMEOUT = 21600
LOCK = Path(__file__).with_name('reference.lock.json')


def reference_argument(parser, *, verify=False):
    group = parser.add_mutually_exclusive_group(required=verify)
    names = ('--root', '--kld-reference-dir') if verify else ('--kld-reference-dir',)
    option = group.add_argument(*names, type=Path, help='Local frozen reference bundle or family folders.')
    group.add_argument('--kld-ground-truth-dir', dest=option.dest, type=Path, help=argparse.SUPPRESS)


def arguments(parser):
    group = parser.add_argument_group('independent KLD')
    reference_argument(group)
    group.add_argument('--kld-lock', type=Path, help='Reviewed lock outside the bundle.')
    group.add_argument('--kld-driver-dir', type=Path, help='Folder of standalone replay drivers.')
    group.add_argument('--kld-timeout', type=float, help='Deadline in seconds per arm.')
    group.add_argument('--kld-resume-dir', type=Path, help='Private directory for verified sequence blocks.')


def validate(args):
    if KLD_GT not in args.batteries:
        require(not any(k.startswith('kld_') and v is not None for k, v in vars(args).items()),
                'Select kld_reference to use KLD options')
        return
    require(args.mode != 'perf', 'Run KLD separately from perf mode')
    if args.kld_timeout is None:
        args.kld_timeout = DEFAULT_TIMEOUT
    require(math.isfinite(args.kld_timeout) and args.kld_timeout > 0, 'Use a positive finite KLD timeout')
    args.kld_lock = args.kld_lock or LOCK
    args.kld_driver_dir = args.kld_driver_dir or args.bin_dir
    if args.mode == 'plan':
        return
    reference = args.kld_reference_dir
    require(reference and reference.is_dir() and not reference.is_symlink(), 'Supply --kld-reference-dir')
    require(args.kld_lock.is_file() and not args.kld_lock.resolve().is_relative_to(reference.resolve()),
            'Supply a reviewed lock outside the reference directory')
    require(args.kld_driver_dir.is_dir(), 'Supply --kld-driver-dir or --bin-dir')
    if args.kld_resume_dir:
        from .kld_capture import private_folder
        path = args.kld_resume_dir
        private_folder(path)
        resume = path.resolve()
        protected = (reference.resolve(), (args.out_dir or Path('qualification')).resolve())
        require(all(not (resume.is_relative_to(root) or root.is_relative_to(resume)) for root in protected),
                'Keep resume data separate from the reference and report folders')


def plan(family):
    from .kld_manifest import TOKENIZER_FILES, UPSTREAM, VOCAB, layout
    from .kld_rows import byte_size
    vocab = VOCAB[family]
    return dict(stage={'qwen4': 'pilot_1', 'nemochonk': 'pilot_2', 'deepseekv41': 'deferred'}.get(family, 'planned'),
                upstream=UPSTREAM[family], driver='crucible-kld-'+family, vocabulary=vocab,
                tokenizer_file=TOKENIZER_FILES.get(family),
                reference_bytes=byte_size(1024, vocab), cache_budget_bytes=12 << 30,
                inputs=['manifest.json', 'reference.lock.json', *(k for k, v in layout(vocab).items()
                        if v.scope in ('reference', 'common'))],
                smoke_only=dict(cases=64, rows=512, context=18432, behaviors=4),
                full=dict(cases=128, rows=1024, context=67584, behaviors=24))


def pack_digest(root):
    from tools.kld_reference.schema import file_sha
    # Bind the actual local tree, not an alias or an unverified checkpoint manifest.
    files = sorted(p for p in root.rglob('*') if p.is_file())
    require(files, 'Missing checkpoint files')
    digest = hashlib.sha256()
    for path in files:
        digest.update(os.fsencode(path.relative_to(root)) + bytes(1))
        digest.update(bytes.fromhex(file_sha(path)))
    return digest.hexdigest()


def _capture(run, bundle, scope, keys):
    from tools.kld_reference.schema import file_sha
    from . import kld_capture, kld_rows
    args = run.args
    driver = args.kld_driver_dir/('crucible-kld-'+run.family)
    require(driver.is_file() and os.access(driver, os.X_OK) and file_sha(driver) == bundle.manifest['build_sha256'],
            'Driver identity differs')
    context = plan(run.family)[scope]['context']
    results = []
    for role in (kld_rows.SHIP, kld_rows.EXACT):
        exact = role == kld_rows.EXACT
        flags = dict(CRUCIBLE_EXACT=str(int(exact)))
        if run.family == 'flashnext':
            flags['CRUCIBLE_PLE_HOST'] = '1'
        cmd = [driver, '--root', bundle.root, '--checkpoint', run.pack['checkpoint'], '--scope', scope,
               '--role', str(role), '--context', str(context)]
        if not exact and run.pack.get('trunk'):
            cmd += ['--trunk', run.pack['trunk']]
        expected = dict(role=role, family=run.family, scope=scope, exact=exact, context=context, spec=0,
                        full_head=True, teacher_forced=True, cold=True, tokenizer_match=True, behavior_complete=True,
                        pack_sha256=bundle.identity['pack_sha256'], build_sha256=bundle.manifest['build_sha256'],
                        trunk=None if exact else bundle.identity['trunk'], kv_profile=bundle.identity['kv_profile'],
                        tower=bundle.identity['tower'])
        results.append(kld_capture.run_driver(cmd, keys=keys, hashes=bundle.hashes(role), role=role,
                       vocab=bundle.vocab, folder=run.folder, timeout=args.kld_timeout,
                       env=environment(run.folder, **flags), resume=args.kld_resume_dir, expected=expected))
    (ship, behavior), (diagnostic, extra) = results
    require(not extra, 'Unexpected diagnostic behavior')
    return ship, diagnostic, behavior


def _run(run, scope):
    from . import kld_manifest, kld_replay
    args = run.args
    root = args.kld_reference_dir
    if not (root/'manifest.json').is_file():
        root = root/run.family
        require(not root.is_symlink(), 'Invalid family directory')
    bundle = kld_manifest.load(root, args.kld_lock, run.family, scope,
                               pack_digest(run.pack['checkpoint']), capture=True)
    require(bundle.approved or scope == 'smoke_only', 'Full qualification requires the release lock')
    require(run.row['config']['sidecars'].get('trunk') == bundle.identity['trunk'], 'Trunk digest differs')
    return kld_replay.verify(bundle, scope, capture=lambda keys: _capture(run, bundle, scope, keys))


def exercise(run):
    scope = 'full' if run.args.mode == 'full' else 'smoke_only'
    with run.test('independent KLD', KLD_GT):
        try:
            result = _run(run, scope)
        except (*WIRE_ERRORS, ImportError, RuntimeError) as exc:
            # Reports must not include payloads, driver diagnostics or local paths.
            run.row['kld'] = dict(plan(run.family)[scope], scope=scope, passed=False,
                                  errors=['Invalid or incomplete independent evidence'])
            raise ValueError('Check the reference lock, inputs and offline driver') from exc
        run.row['kld'] = result
        for cohort, stats in result['summary'].items():
            for direction, values in stats.items():
                if isinstance(values, dict) and values.get('mean') is not None:
                    run.metrics[f'kld.{direction}.{cohort}.mean_nats'] = values['mean']
        require(result['passed'], 'Independent KLD policy failed')
