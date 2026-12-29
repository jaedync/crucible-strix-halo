#!/usr/bin/env python3
"""Require a reproducible MISMATCH for each private change to the production cache and disk-stage headers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import REPO, build, encode_traces, run

BCC = 'engine/serve/batch_conversation_cache.h'
BSD = 'engine/serve/batch_state_disk.h'
CC = 'engine/runtime/conversation_cache.h'

MUTANTS = {
    # engine/serve/batch_conversation_cache.h
    'frontiers-lose-shared': (
        BCC,
        ('common == own ? CacheRetention::Shared : CacheRetention::Session',
         'CacheRetention::Session'),
    ),
    'frontiers-drop-header': (
        BCC,
        ('if (boundary && header > own && header > common) frontiers.push_back',
         'if (false && boundary && header > own && header > common) frontiers.push_back'),
    ),
    'mtp-accept-partial': (
        BCC,
        ('resume.have_carry && resume.mpos == int(resume.length) - 1 &&',
         'resume.have_carry && true &&'),
    ),
    'mtp-ignore-pending': (
        BCC,
        ('resume.have_carry && resume.mpos == int(resume.length) - 1 &&\n'
         '                    resume.pending_tokens.empty();',
         'resume.have_carry && resume.mpos == int(resume.length) - 1;'),
    ),
    'compat-skip-warmup': (
        BCC,
        ('resume.length <= warmup_start && resume.length <= length',
         '((void)warmup_start, true) && resume.length <= length'),
    ),
    'reject-skip-above-limit': (
        BCC,
        ('if (resume.length > std::min(stable, warmup_start)) return "above_limit";',
         'if (false && resume.length > std::min(stable, warmup_start)) return "above_limit";'),
    ),
    'reject-skip-off-grid': (
        BCC,
        ('if (resume.length % size_t(rows)) return "off_grid";',
         'if (false && resume.length % size_t(rows)) return "off_grid";'),
    ),
    'host-floor-drop': (
        BCC,
        ('uint64_t HostReserve() const { return std::max(host_reserve_, host_floor_); }',
         'uint64_t HostReserve() const { return host_reserve_; }'),
    ),
    'spill-budget-room-ignore': (
        BCC,
        ('const uint64_t ceiling = uint64_t(cache_.Budget()) + spill_slack_;\n'
         '    return ceiling > held ? ceiling - held : 0;',
         'const uint64_t ceiling = uint64_t(cache_.Budget()) + spill_slack_;\n'
         '    (void)ceiling; (void)held; return UINT64_MAX;'),
    ),
    'direct-room-drop-margin': (
        BCC,
        ('const uint64_t keep = HostReserve() + direct_margin_;',
         'const uint64_t keep = HostReserve();'),
    ),
    'find-skip-carry-req': (
        BCC,
        ('(!require_mtp_carry || entry.snapshot->resume.have_carry) &&',
         '((void)require_mtp_carry, true) &&'),
    ),
    'ledger-lease-no-free': (
        BCC,
        ('~MemoryLease() { if (ledger) ledger->Update(SnapshotMemoryAction::Free, bytes); }',
         '~MemoryLease() {}'),
    ),
    'has-shared-key-drop': (
        BCC,
        ('if (frontier.retention == CacheRetention::Session && HasSharedKey(ids.first(frontier.position), policy))',
         'if (false && frontier.retention == CacheRetention::Session && HasSharedKey(ids.first(frontier.position), policy))'),
    ),
    'spec-frontier-supersedes': (
        BCC,
        ('auto replaced = frontier.speculative ? Supersession{} :',
         'auto replaced = false ? Supersession{} :'),
    ),
    'oom-skip-unmark': (
        BCC,
        ('return Insert(hist, policy, bytes, std::move(entry), replaced, trusted, trusted || proven);\n'
         '    } catch (const std::bad_alloc&) {\n'
         '      return Unmark(replaced.marked, "memory");',
         'return Insert(hist, policy, bytes, std::move(entry), replaced, trusted, trusted || proven);\n'
         '    } catch (const std::bad_alloc&) {\n'
         '      return Refuse("memory");'),
    ),
    'makeroom-skip-staged-bound': (
        BCC,
        ('const bool check_budget = bytes <= room && staged <= room;',
         'const bool check_budget = bytes <= room && staged == 0;'),
    ),
    'pd-leased-insert-drop': (
        BCC,
        ('if (leased) return Unmark(replaced.marked, "protected");',
         'if (false && leased) return Unmark(replaced.marked, "protected");'),
    ),
    'admit-drop-held': (
        BCC,
        ('if (Held(item) || PdLeased(item)) return int(kKept);',
         'if (PdLeased(item)) return int(kKept);'),
    ),
    'admit-drop-resident-guard': (
        BCC,
        ('if ((resident && tier > kSuperseded) ||',
         'if ((false && resident && tier > kSuperseded) ||'),
    ),
    'freed-ignore-kept': (
        BCC,
        ('const size_t held = bytes.size() - bytes.OwnBytes(kept);',
         'const size_t held = bytes.size() - ((void)kept, bytes.OwnBytes({}));'),
    ),
    'spill-superseded-victims': (
        BCC,
        ('if (!spill_ || tier < kStale) return;',
         'if (!spill_) return;'),
    ),
    'admit-spec-takes-waiting': (
        BCC,
        ('(speculative && (tier == kWaiting || tier == kProbation || &item == shared_floor_))',
         '(false && (tier == kWaiting || tier == kProbation || &item == shared_floor_))'),
    ),
    # engine/serve/batch_state_disk.h
    'disk-fits-tail-no-replay': (
        BSD,
        ('if (!meta.resume.prompt_only) return query.replay && meta.key.size() + 1 <= prompt;',
         'if (!meta.resume.prompt_only) return meta.key.size() + 1 <= prompt;'),
    ),
    'disk-fits-tail-exact-prompt': (
        BSD,
        ('if (!meta.resume.prompt_only) return query.replay && meta.key.size() + 1 <= prompt;',
         'if (!meta.resume.prompt_only) return query.replay && meta.key.size() <= prompt;'),
    ),
    'wait-cause-writing': (
        BSD,
        ('if (status.state == StageState::Reading) return reason == "writing" ? "writer" : reason == "freeing" ? "room" : "reader";',
         'if (status.state == StageState::Reading) return reason == "writing" ? "reader" : reason == "freeing" ? "room" : "reader";'),
    ),
    'wait-cause-freeing': (
        BSD,
        ('if (status.state == StageState::Reading) return reason == "writing" ? "writer" : reason == "freeing" ? "room" : "reader";',
         'if (status.state == StageState::Reading) return reason == "writing" ? "writer" : "reader";'),
    ),
    'wait-cause-busy': (
        BSD,
        ('if (reason == "busy") return "writer";',
         'if (reason == "busy") return "room";'),
    ),
    'stageroom-drop-cap': (
        BSD,
        ('return std::min(kStageCap, staged + (available > keep ? available - keep : 0));',
         'return staged + (available > keep ? available - keep : 0);'),
    ),
    'stageroom-drop-unalloc': (
        BSD,
        ('available -= std::min(available, unallocated);',
         '(void)unallocated;'),
    ),
    'readroom-no-wait': (
        BSD,
        ('return pending && staged + bytes <= StageRoom(staged, available + pending, reserve, unallocated) ? ReadRoomStep::Wait',
         'return false && pending && staged + bytes <= StageRoom(staged, available + pending, reserve, unallocated) ? ReadRoomStep::Wait'),
    ),
    'queue-nonhead-takes': (
        BSD,
        ('return position == 0 && !Prefix(point, reader);',
         'return (void(position), true) && !Prefix(point, reader);'),
    ),
    'disk-keeps-rope-drop': (
        BSD,
        ('inline bool DiskKeepsRope(const ConversationPolicy& policy) { return RopeTenantMode(policy.tenant) == RopeMode::Plain; }',
         'inline bool DiskKeepsRope(const ConversationPolicy& policy) { (void)policy; return true; }'),
    ),
    'direct-refusal-policy': (
        BSD,
        ('return refused == "protected" || refused == "host" || refused == "memory" || refused == "budget";',
         'return refused == "protected" || refused == "host" || refused == "memory" || refused == "budget" || refused == "policy";'),
    ),
    'direct-skip-short-check': (
        BSD,
        ('if (!Enabled() || !DirectRefusal(refused)) return {};\n'
         '    if (!DiskKeepsRope(policy)) return "rope";\n'
         '    if (key.size() < disk_.MinTokens()) return "short";',
         'if (!Enabled() || !DirectRefusal(refused)) return {};\n'
         '    if (!DiskKeepsRope(policy)) return "rope";\n'
         '    if (false && key.size() < disk_.MinTokens()) return "short";'),
    ),
    # engine/runtime/conversation_cache.h
    'prefix-find-skip-tenant': (
        CC,
        ('if (it->policy != policy || it->ids.size() > ids.size() || it->ids.size() > max_length ||',
         'if (((void)policy, false) || it->ids.size() > ids.size() || it->ids.size() > max_length ||'),
    ),
    'reserve-host-drop-budget': (
        CC,
        ('const size_t over = check_budget && held + bytes > budget_ ? held + bytes - budget_ : 0;',
         'const size_t over = ((void)check_budget, (void)held, size_t(0));'),
    ),
}


def mutate(root, name):
    rel, *edits = MUTANTS[name]
    target = root / rel
    text = target.read_text(encoding='utf-8')
    for old, new in edits:
        if old == new or text.count(old) != 1:
            raise ValueError(f'{name}: expected one target in {rel}: {old}')
        text = text.replace(old, new, 1)
    target.write_text(text, encoding='utf-8')


def exercise(name, wire, sanitizer):
    with tempfile.TemporaryDirectory(prefix=f'conv-cache-{name}-') as folder:
        root = Path(folder).resolve()
        os.chmod(root, 0o700)
        if root.is_relative_to(REPO):
            raise ValueError('Set TMPDIR to a directory outside this checkout.')
        shutil.copytree(REPO / 'engine', root / 'engine')
        if name != 'control':
            mutate(root, name)
        program = root / 'driver'
        build(root, program, sanitizer)
        result = run(program, wire, root / 'disk')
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
    if not exercise('control', wire, args.sanitizer):
        return 1
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        caught = sum(pool.map(lambda name: exercise(name, wire, args.sanitizer), names))
    print(f'{caught} of {len(names)} code mutants caught')
    return int(caught != len(names))


if __name__ == '__main__':
    sys.exit(main())
