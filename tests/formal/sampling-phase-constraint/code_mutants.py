#!/usr/bin/env python3
"""Require a reproducible MISMATCH for each private change to a production header."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile

from replay import REPO, build, encode_traces, run

PHASES = 'sampling.h'
PENALTY = 'sampling_penalty.h'
GRAMMAR = 'constraint.h'
FORCED = 'constraint_forced.h'
HEAD = 'head_support.h'

# Each tuple is one change. Each old text occurs one time in its header.
MUTANTS = {
    'shorter-match': (PHASES, ('matched = next;', 'matched = 0;')),
    'partial-match': (PHASES, ('return {s.phase, m};', 'return {s.phase, 0};')),
    'think-end-in-call': (PHASES, ('(s.phase == Phase::Thinking || (in_tool && think_end_closes_tool))',
                                   's.phase == Phase::Thinking')),
    'call-in-thought': (PHASES, ('p == Phase::Thinking ? tool_start_closes_thinking : tool_sampling.has_value();',
                                 'p != Phase::Thinking && tool_sampling.has_value();')),
    'call-end': (PHASES, ('return {!in_tool && tool_sampling ?', 'return {tool_sampling ?')),
    'call-options': (PHASES, ('if (p == Phase::ToolCall && tool_sampling) return *tool_sampling;', '')),
    'output-options': (PHASES, ('return p != Phase::Thinking && output_sampling ? *output_sampling : base;', 'return base;')),
    'split-delimiter': (PHASES, ('std::min(i + 1, pat.size());', 'i + 1 < pat.size() ? 0 : pat.size();')),
    'route-think-end': (PHASES, ('drafts[keep] != think_end_id && ', '')),
    'route-buckets': (PHASES, ('if (buckets.size() > drafts.size()) buckets.resize(drafts.size());', '(void)buckets;')),
    'provisional-stays': (PENALTY, ('for (size_t i = added_.size(); i > 0; --i) history_.Remove(added_[i - 1]);',
                                    'if (added_.size() > 1) history_.Remove(added_.back());')),
    'provisional-uncounted': (PENALTY, ('history_.Add(token);\n    added_.push_back(token);', '(void)token;')),
    'matched-stays': (PENALTY, ('for (size_t i = count; i > 0; --i) history->Remove(drafts[i - 1]);', '(void)count;')),
    'matched-uncounted': (PENALTY, ('prefix.history->Add(token);\n      ++prefix.count;', '(void)token;')),
    'output-stays': (PENALTY, ('    seq_.clear();\n', '')),
    'close-boundary': (PENALTY, ('base.penalty_prompt < 0 ? ids.size() : size_t(base.penalty_prompt)', 'ids.size()')),
    'count-stays': (PENALTY, ('      count_[size_t(token)] = 0;\n', '')),
    'prompt-flag': (PENALTY, ('      flags_[size_t(token)] |= kPrompt;\n', '')),
    'sequence-stays': (PENALTY, ('      seq_.pop_back();\n', '')),
    'stale-dry-add': (PENALTY, ('seq_.push_back(token);\n    dry_cache_valid_ = false;', 'seq_.push_back(token);')),
    'stale-dry-remove': (PENALTY, ('          break;\n        }\n      }\n    }\n    dry_cache_valid_ = false;',
                                   '          break;\n        }\n      }\n    }')),
    'dry-certificate': (PENALTY, ('return id > 0 && o.DryActive() && GreedySpan(o);', 'return id > 0 && o.DryActive();')),
    'phase-of-pass': (PENALTY, ('    phase = phases.Next(phase, token);\n    return token;', '    return token;')),
    'call-start': (GRAMMAR, ('token == call_start_ && AllowsReasoning(token)', 'token == call_start_')),
    'call-text': (GRAMMAR, ('AllowsReasoning(token) && OpenThoughtCall(token)) return true;',
                            'AllowsReasoning(token)) return OpenThoughtCall(token);')),
    'ended-call': (GRAMMAR, ('phase_ == Phase::kThoughtCall && thought_calls_.back()->Terminated();', 'false;')),
    'ended-call-mask': (GRAMMAR, ('if (!thought_calls_.back()->Terminated()) {', 'if (true) {')),
    'ended-call-accept': (GRAMMAR, ('if (thought_calls_.back()->Terminated()) return false;', '')),
    'undo-arm': (GRAMMAR, ('kind == kArm) {\n        phase_ = Phase::kInThink;', 'kind == kArm) {')),
    'undo-first-token': (GRAMMAR, ('if (kind == kEnterGrammar) phase_ = Phase::kPendingThink;', '')),
    'undo-enter': (GRAMMAR, ('kind == kEnterThink) {\n        phase_ = Phase::kPendingThink;', 'kind == kEnterThink) {')),
    'undo-reopen': (GRAMMAR, ('kind == kReopenThink) {\n        phase_ = Phase::kArmed;', 'kind == kReopenThink) {')),
    'undo-drop': (GRAMMAR, ('kind == kDropThoughtCall) {\n        phase_ = Phase::kThoughtCall;', 'kind == kDropThoughtCall) {')),
    'undo-older-call': (GRAMMAR, ('        thought_call = 0;\n', '')),
    'undo-first-call': (GRAMMAR, ('if (call_tokens_ > 0) --call_tokens_;', '')),
    'undo-count': (GRAMMAR, ('++thought_call;\n        --counts.tokens;', '++thought_call;')),
    'undo-window': (GRAMMAR, ('history_.end() - kConstraintRollback', 'history_.end() - kConstraintRollback / 4')),
    'undo-call-window': (GRAMMAR, ('thought_calls_.size() > size_t(kConstraintRollback)', 'thought_calls_.size() > 4')),
    'walk-keeps-tokens': (GRAMMAR, ('    Rollback(legal);\n', '')),
    'mask-stop': (GRAMMAR, ('if (complete) words[size_t(stop_) / 32] |= 1u << (stop_ % 32);', '(void)complete;')),
    'mask-hidden': (GRAMMAR, ('if (text_mask_ && token != stop_ && !MaskAllows(*text_mask_, token)) return false;', '')),
    'mask-control': (GRAMMAR, ('start_ ? 0 : std::clamp(think_min_token_, 0, vocab_)', '0 * think_min_token_')),
    'late-reopen': (GRAMMAR, ('call_tokens_ == 0 && token == think_start_', 'token == think_start_')),
    'free-text': (GRAMMAR, ('(start_ || think_min_token_ <= 0) && !text_mask_;', '(start_ || think_min_token_ <= 0);')),
    'free-control': (GRAMMAR, ('(start_ || think_min_token_ <= 0) && !text_mask_;', '!text_mask_;')),
    'no-dead-end': (GRAMMAR, ('  c.MarkDeadEnd();\n', '')),
    'row-phase': (GRAMMAR, ('    phase = phases.Next(phase, target);\n', '')),
    'row-history': (GRAMMAR, ('if (drafts_seen) drafts_seen->Add(target);', '')),
    'row-after-reject': (GRAMMAR, ('target != input[size_t(row) + 1] || ', '')),
    'plan-keeps-tokens': (FORCED, ('~Restore() { c.Rollback(accepted); }', '~Restore() {}')),
    'plan-room': (FORCED, ('restore.accepted == cap || c.Terminated()', 'c.Terminated()')),
    'plan-stop': (FORCED, ('token == c.StopToken() || IsStopToken(stops, token) || !c.Accept(token)', '!c.Accept(token)'),
                  ('    ++restore.accepted;\n    if (c.Terminated()) break;', '    ++restore.accepted;')),
    'plan-order': (FORCED, ('kept == prefix.size() && ', '')),
    'plan-guess': (FORCED, ('return ids.size() == 1;', 'return ids.size() >= 1;')),
    'head-history': (HEAD, ('      prefix.Add(token);\n', '')),
    'head-phase': (HEAD, ('      phase = phases.Next(phase, token);\n', '')),
}


def mutate(root, name):
    header, *edits = MUTANTS[name]
    target = root / 'engine/runtime' / header
    text = target.read_text(encoding='utf-8')
    for old, new in edits:
        if old == new or text.count(old) != 1:
            raise ValueError(f'{name}: expected one target in {header}: {old}')
        text = text.replace(old, new, 1)
    target.write_text(text, encoding='utf-8')


def exercise(name, wire, sanitizer):
    with tempfile.TemporaryDirectory(prefix=f'sampling-{name}-') as folder:
        root = Path(folder).resolve()
        if root.is_relative_to(REPO):
            raise ValueError('Set TMPDIR to a directory outside this checkout.')
        shutil.copytree(REPO / 'engine', root / 'engine')
        if name != 'control':
            mutate(root, name)
        program = root / 'driver'
        build(root, program, sanitizer, strict=name == 'control')  # a change can leave an unused name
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
    print('BROKEN', name, result.returncode, result.stderr[-2000:], flush=True)
    return False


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
    if not exercise('control', wire, args.sanitizer):
        return 1
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        caught = sum(pool.map(lambda name: exercise(name, wire, args.sanitizer), names))
    print(f'{caught} of {len(names)} code mutants caught')
    return int(caught != len(names))


if __name__ == '__main__':
    sys.exit(main())
