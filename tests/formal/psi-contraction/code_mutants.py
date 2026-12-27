#!/usr/bin/env python3
"""Build one header change per private tree. Only an explicit replay mismatch counts as a kill."""
import argparse
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from replay import HERE, REPO, build, encode_traces, run


def mutations():
    changes = {}

    def add(name, header, old, new):
        changes[name] = (header + '.h', old, new)

    for key, header, pool, opts, result in (
        ('shared', 'kv_segment_controller', 'pool_.', 'config_', 'shrink'),
        ('qsa', 'qwen4_kv_pool', 'kv_pool_->', 'opts_', 'sr'),
    ):
        def controller(name, old, new):
            add(f'{key}-{name}', header, old, new)

        # #492: recording the cause only for synchronous frees misses a delayed spill.
        cause = 'retiring_from_pressure_ = (reason == ShrinkReason::Pressure);'
        controller('sync-only', cause,
                   f'retiring_from_pressure_ = (reason == ShrinkReason::Pressure && {result}.ready_to_finalize);')
        controller('pressure-bit', cause, 'retiring_from_pressure_ = false;')
        controller('manual-arms', cause, 'retiring_from_pressure_ = true;')
        controller('no-stamp', 'if (retiring_from_pressure_)', 'if (false)')
        controller('cooldown', '>= nemochonk::kPsiShrinkCooldownSeconds', '>= 0.0')
        controller('late-cooldown', '>= nemochonk::kPsiShrinkCooldownSeconds', '> nemochonk::kPsiShrinkCooldownSeconds')
        controller('free-pinned', f'if (!{pool}CanFinalizeRetiringSegment()) return false;', '')
        controller('double-release', f'if ({pool}AllocatedSegments() < before) return true;', '')
        controller('disabled-idle', 'if (idle_shrink_seconds_ > 0.0 &&', 'if (')
        controller('idle-blocked', 'if (idle_shrink_seconds_ > 0.0 &&',
                   'if (ElapsedSeconds() - last_psi_shrink_s_ >= 10.0 && idle_shrink_seconds_ > 0.0 &&')
        controller('idle-early', 'last_high_usage_s_ >= idle_shrink_seconds_', 'last_high_usage_s_ >= 0.0')
        probe = f'if (!nemochonk::HostBelowReserve(pressure_.ReadFresh(), {opts}.reserve_bytes)) break;'
        controller('stop-after-one', probe, 'break;')
        controller('no-reprobe', probe, '')

    add('full', 'kv_spill_io', '*ps.psi_full_avg10 >= kTightPsi', '*ps.psi_full_avg10 > kTightPsi')
    add('some', 'kv_spill_io', '*ps.psi_some_avg10 < kTightPsi', '*ps.psi_some_avg10 <= kTightPsi')
    add('gpu', 'kv_spill_io', 'if (ps.gpu.has_value()) {', 'if (false) {')
    add('no-host', 'kv_spill_io', '!ps.valid || ps.gpu_stale', 'ps.gpu_stale')
    add('stale', 'kv_spill_io', '!ps.valid || ps.gpu_stale', '!ps.valid')
    add('edge', 'kv_spill_io', 'return effective_available < ', 'return effective_available <= ')
    add('reserve', 'kv_spill_io', 'ps.valid && ps.host_available_bytes < reserve_bytes;',
        'ps.valid && ps.host_available_bytes <= reserve_bytes;')
    add('cma', 'meminfo', 'if (key != "MemAvailable:" && key != "CmaFree:")', 'if (key != "MemAvailable:")')
    add('cma-clamp', 'meminfo', '*available > cma_free ?', 'true ?')
    add('units', 'meminfo', 'unit != "kB" || ', '')
    add('trailing', 'meminfo', ' || (input >> extra)', '')
    add('overflow', 'meminfo', ' || kib > UINT64_MAX / 1024', '')
    add('floor', 'kv_page_pool_segments', 'segments_.size() <= min_segments_', 'segments_.size() < min_segments_')
    add('capacity', 'kv_page_pool_segments', 'uint64_t(counts_.active_unique_pages) + ', '')
    add('outside-spill', 'kv_page_pool_segments', ' + uint64_t(spilling_outside_tail)', '')
    add('idle-cold', 'kv_page_pool_segments', 'if (tail.pages_cold != tail.pages_expired) return false;', '')
    add('expire-early', 'kv_page_pool_segments', 'if (now_s - page.cold_since_s < config_.cold_max_idle_seconds)',
        'if (false)')
    add('idle-once', 'kv_page_pool', 'return config_.cold_max_idle_seconds > 0.0 && sequences_.empty();',
        'return false;')
    add('release-target', 'kv_pool_release', 'target = std::max(target, pool.MinSegments());',
        'target = pool.MinSegments();')
    return changes


def replace_once(source, old, new):
    if source.count(old) != 1 or old == new:
        raise ValueError(f'Expected a unique change: {old}')
    return source.replace(old, new, 1)


def exercise(parent, name, mutation, wire, sanitize):
    with tempfile.TemporaryDirectory(prefix=name + '-', dir=parent) as directory:
        root = Path(directory)
        # The mock uses a relative include. Keep it in the same tree as the changed headers.
        (root / 'tests').mkdir()
        shutil.copy(REPO / 'tests/mock_qsa_kv_slab.h', root / 'tests')
        shutil.copytree(REPO / 'engine', root / 'engine',
                        ignore=shutil.ignore_patterns('*.hip', '*.cc', '*.cpp', '*.o', '*.py'))
        if mutation:
            header, old, new = mutation
            path = root / 'engine/runtime' / header
            path.write_text(replace_once(path.read_text(encoding='utf-8'), old, new), encoding='utf-8')
        binary = root / 'conformance'
        build(root, binary, sanitize)
        result = run(binary, wire)
    if result.returncode == 0:
        if not mutation:
            print('PASS unchanged control:', result.stdout.strip(), flush=True)
            return True
        print('SURVIVED', name, flush=True)
        return False
    mismatch = next((s for s in result.stderr.splitlines() if s.startswith('MISMATCH ')), None)
    if mutation and result.returncode == 42 and mismatch:
        print('caught', name, mismatch, flush=True)
        return True
    raise RuntimeError(f'{name}: unexpected exit {result.returncode}\n{result.stderr[-1600:]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--no-sanitize', action='store_true')
    args = parser.parse_args()
    changes = mutations()
    names = args.names or list(changes)
    if set(names) - changes.keys() or len(set(names)) != len(names):
        parser.error('Specify unique names from mutations().')
    wire = encode_traces(HERE / 'traces.itf.jsonl.gz')
    if args.build:
        args.build.mkdir(parents=True, exist_ok=True)
    exercise(args.build, 'control', None, wire, not args.no_sanitize)
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(exercise, args.build, name, changes[name], wire, not args.no_sanitize) for name in names]
        caught = sum(job.result() for job in jobs)
    print(f'{caught} of {len(names)} code mutants caught')
    return int(caught != len(names))


if __name__ == '__main__':
    raise SystemExit(main())
