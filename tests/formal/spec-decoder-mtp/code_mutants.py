#!/usr/bin/env python3
"""Require a reproducible MISMATCH for each private change to a production header."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import REPO, build, encode_traces, run

DECODER = 'batch_spec_decoder.h'
ACCEPT = 'batch_spec_accept.h'
PROPOSE = 'batch_spec_propose.h'
WARMUP = 'batch_spec_warmup.h'
HISTORY = 'batch_mtp_history.h'
SLOTS = 'batch_mtp_slots.h'

# Each entry mutates one guard, boundary, or state transition in a temporary copy of engine/serve/.
MUTANTS = {
    # batch_spec_warmup.h (8 mutants)
    'extend-no-clamp': (
        WARMUP,
        ('state.mtp_start = std::min(state.mtp_start, cached);', 'state.mtp_start = state.mtp_start;'),
    ),
    'extend-skip-trim': (
        WARMUP,
        ('if (!s.ctoks.empty()) Trim(s, 1);', '(void)s;'),
    ),
    'pd-skip-origin-check': (
        WARMUP,
        (
            'if (!held || held->length != cached || held->origin < state.mtp_start || held->origin >= cached)',
            'if (!held || held->length != cached || held->origin >= cached)',
        ),
    ),
    'restored-carry-dropped': (
        WARMUP,
        (
            'else if (restored_carry && cached == r.ids.size()) {',
            'else if (false && restored_carry && cached == r.ids.size()) {',
        ),
    ),
    'chunk-skip-carry': (
        WARMUP,
        (
            'const int pairs = warm_rows - 1 + int(s.have_carry);\n'
            '  if (pairs > 0) FitMtp(s, pairs, 1);\n'
            '  // A long warm-up',
            'const int pairs = warm_rows - 1;\n'
            '  if (pairs > 0) FitMtp(s, pairs, 1);\n'
            '  // A long warm-up',
        ),
    ),
    'chunk-stacks-skip-reset': (
        WARMUP,
        (
            'if (!s.mtp_needs_reset) {\n      s.mtp_needs_reset = true;\n      ++s.mtp_restarts;\n    }',
            'if (!s.mtp_needs_reset) {\n      s.mtp_needs_reset = false;\n      ++s.mtp_restarts;\n    }',
        ),
    ),
    'dflash-extend-cross-tenant': (
        WARMUP,
        (
            'if (!extending || !same_tenant || !engine_.DFlashExtend(slot, int(r.ids.size()), int(cached)))',
            'if (!extending || !engine_.DFlashExtend(slot, int(r.ids.size()), int(cached)))',
        ),
    ),
    'mtp-off-extend-bypass': (
        WARMUP,
        ('if (!s.dflash && !s.mtp_off && !s.mtp_needs_reset) {', 'if (!s.dflash && !s.mtp_needs_reset) {'),
    ),
    'fresh-open-no-zero-carry': (
        WARMUP,
        (
            'Zero(carry_[slot], kWide);\n    state.origin = std::max(cached, state.mtp_start);',
            '(void)carry_[slot];\n    state.origin = std::max(cached, state.mtp_start);',
        ),
    ),
    # batch_spec_accept.h (11 mutants)
    'truncate-off-by-one': (
        ACCEPT,
        ('if (depth > 0) engine_.Truncate(p.base + accepted + 1);', 'if (depth > 0) engine_.Truncate(p.base + accepted);'),
    ),
    'truncate-zero-depth': (
        ACCEPT,
        ('if (depth > 0) engine_.Truncate(p.base + accepted + 1);', 'engine_.Truncate(p.base + accepted + 1);'),
    ),
    'dflash-solo-queues': (
        ACCEPT,
        (
            'if (s.dflash && packed) draft_commits_.push_back({s.slot, int(p.base), first, accepted + 1});\n'
            '  else if (s.dflash && depth > 0) engine_.DFlashCommit(int(p.base), accepted + 1, first);',
            'if (s.dflash && (packed || depth > 0)) draft_commits_.push_back({s.slot, int(p.base), first, accepted + 1});',
        ),
    ),
    'replay-stale': (
        ACCEPT,
        ('s.replay = accepted;\n  s.proposed += depth;', 's.replay = 0;\n  s.proposed += depth;'),
    ),
    'tally-skip-proposed': (
        ACCEPT,
        ('s.proposed += depth;\n  s.accepted += accepted;', 's.accepted += accepted;'),
    ),
    'overlap-skip-mpos': (
        ACCEPT,
        ('s.mpos += accepted;\n      CopyTrunk(stk_[s.slot], 0, first + accepted, 1);', 'CopyTrunk(stk_[s.slot], 0, first + accepted, 1);'),
    ),
    'overlap-copy-row0': (
        ACCEPT,
        ('CopyTrunk(stk_[s.slot], 0, first + accepted, 1);', 'CopyTrunk(stk_[s.slot], 0, first, 1);'),
    ),
    'overlap-with-grammar': (
        ACCEPT,
        ('overlap = input.size() > 1 && !s.grammar && !s.mtp_off &&', 'overlap = input.size() > 1 && !s.mtp_off &&'),
    ),
    'pending-wrong-row': (
        ACCEPT,
        (
            'CopyTrunk(stk_[s.slot], int(s.ctoks.size()), first, 1);\n    s.ctoks.push_back(verified.front());',
            'CopyTrunk(stk_[s.slot], 0, first, 1);\n    s.ctoks.push_back(verified.front());',
        ),
    ),
    'flush-drop-newest': (
        ACCEPT,
        ('Copy(stk, stk + size_t(kMaxRows) * kWide, kWide);\n  s.ctoks = {s.ctoks.back()};', 's.ctoks.clear();'),
    ),
    'mtp-off-accept-bypass': (
        ACCEPT,
        ('if (s.mtp_off) return verified;', '(void)verified;'),
    ),
    'mtp-off-packed-bypass': (
        ACCEPT,
        (
            'if (s.mtp_off) { Emit(s, std::span<const int>(&tokens[i], 1)); continue; }',
            'if (false && s.mtp_off) { Emit(s, std::span<const int>(&tokens[i], 1)); continue; }',
        ),
    ),
    'packed-skip-flush-off': (
        ACCEPT,
        ('const bool skip_flush = ids.size() >= size_t(crucible::kArDecoders);', 'const bool skip_flush = false;'),
    ),
    # batch_spec_propose.h (7 mutants)
    'reset-skip-ensure': (
        PROPOSE,
        ('if (cap > 0) EnsureMtpReady(s);', '(void)cap;'),
    ),
    'mtp-off-not-set': (
        PROPOSE,
        ('if (bound <= 0) s.mtp_off = true;', 'if (bound <= 0) s.mtp_off = false;'),
    ),
    'mtp-off-propose-all-bypass': (
        PROPOSE,
        (
            'if ((!group_draws && !s.ActiveSampling().GreedyProposal()) || s.mtp_off || cap[i] <= 0 || remaining[i] <= 1)',
            'if ((!group_draws && !s.ActiveSampling().GreedyProposal()) || cap[i] <= 0 || remaining[i] <= 1)',
        ),
    ),
    'stop-chain-past-stop': (
        PROPOSE,
        (
            'if (q * engine_.DraftPrior() < s.draft_q || crucible::IsStopToken(s.stops, drafts.back())) break;',
            'if (q * engine_.DraftPrior() < s.draft_q) break;',
        ),
    ),
    'grammar-no-cut': (
        PROPOSE,
        (
            'if (s.grammar) CutConstrained(s, drafts);\n'
            '      p.input.insert(p.input.end(), drafts.begin(), drafts.end());\n'
            '      p.consumed = true;',
            'p.input.insert(p.input.end(), drafts.begin(), drafts.end());\n'
            '      p.consumed = true;',
        ),
    ),
    'skip-drafts-off': (
        PROPOSE,
        ('if (pure_ar_skip) return SkipDrafts(ids, last, position);', '(void)pure_ar_skip;'),
    ),
    'lookup-skip-mpos': (
        PROPOSE,
        (
            'engine_.Mtp(stk_[s.slot], s.ctoks.data(), rows, s.mpos, false);\n'
            '        s.mpos += rows;\n'
            '        p.lookup = true;',
            'engine_.Mtp(stk_[s.slot], s.ctoks.data(), rows, s.mpos, false);\n'
            '        p.lookup = true;',
        ),
    ),
    'lead-disabled': (
        PROPOSE,
        ('if (bound <= 0) return;\n  engine_.SelectStream(s.slot);', 'if (bound <= 0 || true) return;\n  engine_.SelectStream(s.slot);'),
    ),
    # batch_spec_decoder.h (7 mutants)
    'close-skips-snapshot': (
        DECODER,
        ('closed_.at(size_t(s.slot)) = Closed{s.mpos, s.ctoks, s.Full()};', 'closed_.at(size_t(s.slot)).reset();'),
    ),
    'close-no-zero-carry': (
        DECODER,
        (
            'Zero(carry_[s.slot], kWide);\n      restored_carry_.at(size_t(s.slot)) = false;',
            'restored_carry_.at(size_t(s.slot)) = false;',
        ),
    ),
    'settle-reuses-closed': (
        DECODER,
        (
            'const auto closed = std::exchange(closed_.at(size_t(slot)), std::nullopt);',
            'const auto closed = closed_.at(size_t(slot));',
        ),
    ),
    'dflash-settle-no-drain': (
        DECODER,
        (
            'if (!draft_commits_.empty()) {\n'
            '        engine_.DFlashCommitPacked(draft_commits_);\n'
            '        draft_commits_.clear();\n'
            '      }',
            'draft_commits_.clear();',
        ),
    ),
    'can-pair-pd-dflash': (
        DECODER,
        ('if (engine_.HasDFlash2()) return false;', 'if (engine_.HasDFlash2()) return true;'),
    ),
    'fork-no-copy': (
        DECODER,
        ('Copy(carry_[s.slot], carry_[donor.slot], kWide);\n    s.have_carry = true;', 'return;'),
    ),
    'fit-no-restart': (
        DECODER,
        (
            'if (!crucible::MtpRestart(s.mpos, catchup, requested, engine_.StreamMtpRows(s.slot))) return;',
            'return;',
        ),
    ),
    # batch_mtp_history.h (5 mutants)
    'continues-ignores-prefix': (
        HISTORY,
        ('return r.spec > 0 && r.max_tokens > 1 && r.mtp_prefix == 0;', 'return r.spec > 0 && r.max_tokens > 1;'),
    ),
    'tail-flush-past-mtp': (
        HISTORY,
        ('if (logical - 1 > size_t(std::max(mtp_rows, 0))) return std::nullopt;', '(void)mtp_rows;'),
    ),
    'tail-flush-le-mpos': (
        HISTORY,
        (
            'if (mpos < 0 || !pending || logical <= size_t(mpos) || logical > size_t(mpos) + pending) return std::nullopt;',
            'if (mpos < 0 || !pending || logical > size_t(mpos) + pending) return std::nullopt;',
        ),
    ),
    'pd-warmup-fits-bypass': (
        HISTORY,
        ('return PdMtpWarmupSpan(r.ids.size(), r.mtp_prefix) <= size_t(mtp_rows);', 'return true;'),
    ),
    'restore-limit-wrong': (
        HISTORY,
        ('return r.ids.size() < 2 ? 0 : r.ids.size() - 1;', 'return r.ids.size();'),
    ),
    # batch_mtp_slots.h (1 mutant)
    'carry-floats-short': (
        SLOTS,
        ('static constexpr size_t kCarryFloats = size_t(kWide);', 'static constexpr size_t kCarryFloats = size_t(kWide) - 1;'),
    ),
}


def mutate(root, name):
    header, *edits = MUTANTS[name]
    target = root / 'engine/serve' / header
    text = target.read_text(encoding='utf-8')
    for old, new in edits:
        if old == new or text.count(old) != 1:
            raise ValueError(f'{name}: expected one target in {header}: {old}')
        text = text.replace(old, new, 1)
    target.write_text(text, encoding='utf-8')


def exercise(name, wire, sanitizer):
    with tempfile.TemporaryDirectory(prefix=f'spec-mut-{name}-') as folder:
        root = Path(folder).resolve()
        if root.is_relative_to(REPO):
            raise ValueError('Set TMPDIR to a directory outside this checkout.')
        shutil.copytree(REPO / 'engine', root / 'engine')
        if name != 'control':
            mutate(root, name)
        program = root / 'driver'
        build(root, program, sanitizer)
        result = run(program, wire)
    if name == 'control' and result.returncode == 0 and result.stdout.startswith('PASS '):
        print('control:', result.stdout.strip(), flush=True)
        return True
    if name != 'control' and result.returncode == 0:
        print('SURVIVED', name, flush=True)
        return False
    mismatch = next((s for s in result.stderr.splitlines() if s.startswith('MISMATCH ')), None)
    if name != 'control' and result.returncode == 42 and mismatch:
        print('caught', name, mismatch, flush=True)
        return True
    raise RuntimeError(f'{name}: unexpected exit {result.returncode}\n{result.stderr[-2000:]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--sanitizer', choices=('none', 'asan'), default='none')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    names = args.names or list(MUTANTS)
    if args.jobs < 1 or set(names) - MUTANTS.keys() or len(names) != len(set(names)):
        parser.error('Use a positive job count and unique names from MUTANTS.')
    wire = encode_traces()
    exercise('control', wire, args.sanitizer)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        caught = sum(pool.map(lambda name: exercise(name, wire, args.sanitizer), names))
    print(f'{caught} of {len(names)} code mutants caught')
    return int(caught != len(names))


if __name__ == '__main__':
    sys.exit(main())
