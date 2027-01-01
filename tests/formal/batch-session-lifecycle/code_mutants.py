#!/usr/bin/env python3
"""Require a MISMATCH of the replay for each private change to a header of engine/serve."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile

from replay import PARTS, REPO, build, encode_traces, run

SESSION = 'batch_session.h'
SLOTS = 'batch_session_slots.h'
OPEN = 'batch_session_open.h'
COPIES = 'batch_session_copies.h'
PREFILL = 'batch_session_prefill.h'
PUBLISH = 'batch_session_publish.h'
DECODE = 'batch_session_decode.h'
DISK = 'batch_state_disk.h'

# A header and its edits. Each model mutant of fv.json and stage.fv.json names the change here that it mirrors.
MUTANTS = {
    'sent-prompt-again': (PREFILL,
        ('if (PromptSent(*found->second))',
         'if (false && PromptSent(*found->second))'),),
    'prompt-not-sent': (PREFILL,
        ('    send = cache_.pd_export(id,',
         '    cache_.pd_export(id,'),),
    'other-token-in-event': (PREFILL,
        ('  return Publish(state.id, token);',
         '  auto events = Publish(state.id, token);\n  events.front().token = 7;\n  return events;'),),
    'tail-of-another-prompt': (SLOTS,
        ('held->key.size() < prompt.Size() && prompt.StartsWith(held->key);',
         'held->key.size() < prompt.Size();'),),
    'point-of-another-prompt': (SLOTS,
        ('return prompt.StartsWith(point); });',
         'return (void(prompt.StartsWith(point)), true); });'),),
    'keep-longer-points': (OPEN,
        ('  checkpoints_.Keep(slot, hit.slot || plan.point ? hit.tokens : 0);',
         '  if (hit.slot || plan.point) checkpoints_.Keep(slot, hit.tokens);'),),
    'tail-run-is-cold': (OPEN,
        ('  return !hit.tail && hit.replay == 0 &&\n         (!owned',
         '  return hit.replay == 0 &&\n         (!owned'),),
    'twin-takes-any-point': (COPIES,
        ('return point.addons == addons && point.cold &&',
         'return point.addons == addons &&'),),
    'open-keeps-tail': (OPEN,
        ('  resident_[size_t(slot)].reset();  // this request writes the slot',
         ''),),
    'refused-copy-keeps-flag': (OPEN,
        ('    owned.frontier_copy = hit.tokens > 0;',
         '    owned.frontier_copy = plan.donor.has_value();'),),
    'tail-covers-prompt': (SLOTS,
        ('held->key.size() < prompt.Size() && prompt',
         'held->key.size() <= prompt.Size() && prompt'),),
    'outputs-of-another-tenant': (SLOTS,
        ('return checkpoints_.Best(slot, prompt.Key(), request.tenant, accept,',
         'return checkpoints_.Best(slot, prompt.Key(), kLocalTenant, accept,'),),
    'twin-of-another-tenant': (COPIES,
        ('  const ServeRequest& request = state.options;\n  if (!twin_ || !exact_resume_ || !cache_.point_copy',
         '  ServeRequest request = state.options;\n  request.tenant = kLocalTenant;\n'
         '  if (!twin_ || !exact_resume_ || !cache_.point_copy'),),
    'one-token-without-prompt-end': (PREFILL,
        ('  if (ends) FinishPrompt(state, token);',
         ''),),
    'prompt-end-twice': (PREFILL,
        ('  auto ends = std::exchange(prompt_ends_, {});',
         '  auto ends = prompt_ends_;'),),
    'no-hold': (PUBLISH,
        ('    state.held = true;',
         '    state.held = false;'),),
    'drop-frontier': (SLOTS,
        ('if (checkpoints_.At(slot, index).hist.size() > keep) cache_.handover(',
         'if (keep == 1) cache_.handover('),),
    'handover-skips-peer-copy': (SLOTS,
        ('if (checkpoints_.At(slot, index).hist.size() > keep) cache_.handover(',
         'if (checkpoints_.At(slot, index).hist.size() > keep && checkpoints_.Frontiers(1 - slot).empty()) cache_.handover('),),
    'host-tail-drops-frontier': (SLOTS,
        ('  if (!FrontiersOn()) return;\n  size_t keep = 0;\n'
         '  if (resident) keep = cache_.resume_host && cache_.resume_host(request, *resident) ? 0 : SIZE_MAX;',
         '  if (!FrontiersOn()) return;\n  size_t keep = 0;\n  if (resident) keep = SIZE_MAX;'),),
    'copy-moves-point': (COPIES,
        ('  if (cache_.twin_copied) cache_.twin_copied(state.slot, from, tokens, point.kind);',
         '  checkpoints_.Keep(from, 0);'),),
    'refused-append-releases': (OPEN,
        ('  CheckAppend(old, request);',
         '  try { CheckAppend(old, request); } catch (...) { old.held = false; throw; }'),),
    'busy-slot': (SLOTS,
        ('    if (used || !RequestFitsContext(',
         '    if ((void(used), false) || !RequestFitsContext('),),
    'step-before-settle': (DECODE,
        ('std::vector<BatchEvent> BatchSession<E>::Step(const std::vector<uint64_t>& ids) {\n  SettlePrompt();',
         'std::vector<BatchEvent> BatchSession<E>::Step(const std::vector<uint64_t>& ids) {'),),
    'copy-again': (PREFILL,
        ('  if (state.header_tried || state.cursor != 0) return;',
         '  if (state.append_bulk) return;'),
        ('  if (state.cached != 0 || !exact_resume_',
         '  if (!exact_resume_'),),
    'append-keeps-owner': (OPEN,
        ('  state->owner = --append_owner_;',
         '  state->owner = old.owner;'),),
    'floor-without-tails': (SLOTS,
        ('    if (Resumable(slot, request, prompt)) floor =',
         '    if (slot < 0) floor ='),),
    'floor-without-points': (SLOTS,
        ('      if (const auto best = BestPoint(slot, request, prompt)) floor =',
         '      if (const auto best = BestPoint(slot, request, prompt); best && slot < 0) floor ='),),
    'poison-not-set': (SESSION,
        ('    catch (...) { poisoned_ = true; throw; }',
         '    catch (...) { throw; }'),),
    'poison-ignored': (SESSION,
        ('    if (poisoned_) throw std::runtime_error("batch worker state',
         '    if (false) throw std::runtime_error("batch worker state'),),
    'poison-clears': (SESSION,
        ('    if (poisoned_) throw std::runtime_error("batch worker state',
         '    if (std::exchange(const_cast<bool&>(poisoned_), false)) throw std::runtime_error("batch worker state'),),
    'lost-ticket-stays-off-disk': (SLOTS,
        ('cache_.pd_skip_stage(request, position == 0 && read)) return {};',
         '(void(cache_.pd_skip_stage(request, position == 0 && read)), true)) return {};'),),
    'ticket-reads-disk': (SLOTS,
        ('cache_.pd_skip_stage(request, position == 0 && read)) return {};',
         '(void(cache_.pd_skip_stage(request, position == 0 && read)), false)) return {};'),),
    'prompt-end-queued-twice': (PREFILL,
        ('  if (!ends && active_.contains(id)) prompt_ends_.push_back(',
         '  for (int i = 0; i < 2; ++i) if (!ends && active_.contains(id)) prompt_ends_.push_back('),),
    'extra-unmatched-end': (PREFILL,
        ('  if (!ends && active_.contains(id)) prompt_ends_.push_back(',
         '  for (int i = 0; i < 2; ++i) if (!ends && active_.contains(id)) prompt_ends_.push_back('),
        ('PromptEnd{id, start_cursor, rows, launch.bulk, token, -1}',
         'PromptEnd{id, start_cursor, rows, launch.bulk, token + i, -1}')),
    'extra-end-at-another-row': (PREFILL,
        ('  if (!ends && active_.contains(id)) prompt_ends_.push_back(',
         '  for (int i = 0; i < 2; ++i) if (!ends && active_.contains(id)) prompt_ends_.push_back('),
        ('PromptEnd{id, start_cursor, rows, launch.bulk, token, -1}',
         'PromptEnd{id, start_cursor, rows - i, launch.bulk, token, -1}')),
    'prompt-end-of-another-token': (PREFILL,
        ('PromptEnd{id, start_cursor, rows, launch.bulk, token, -1}',
         'PromptEnd{id, start_cursor, rows, launch.bulk, token + 1, -1}'),),
    # The events of a command: their order, their request, its generation and its origin.
    'step-answers-reversed': (DECODE,
        ('    for (uint64_t id : batch) ordered.push_back(std::move(outputs.at(id)));\n    PublishOutputs(ordered, events);\n    return events;',
         '    for (uint64_t id : batch) ordered.insert(ordered.begin(), std::move(outputs.at(id)));\n'
         '    PublishOutputs(ordered, events);\n    return events;'),),
    'done-with-other-cached-rows': (PUBLISH,
        ('    done.cache_save_refused = state.refused;',
         '    done.cache_save_refused = state.refused;\n    done.cached_tokens = 999;'),),
    'opened-without-context': (OPEN,
        ('  opened.slot_context = contexts_[size_t(state.slot)];\n',
         ''),),
    'done-of-unknown-request': (PUBLISH,
        ('    events.push_back(done);\n    if (CanSaveTail(',
         '    events.push_back(done);\n    done.request_id = 99;\n    events.push_back(done);\n    if (CanSaveTail('),),
    'held-before-token': (PUBLISH,
        ('    held.held = true;\n    events.push_back(std::move(held));',
         '    held.held = true;\n    events.insert(events.begin(), std::move(held));'),),
    'held-event-missing': (PUBLISH,
        ('    held.held = true;\n    events.push_back(std::move(held));',
         '    held.held = true;'),),
    'event-of-another-generation': (PUBLISH,
        ('  const BatchEvent event{id, state.generation, token,',
         '  const BatchEvent event{id, state.generation + 1, token,'),),
    'append-opens-new-generation': (OPEN,
        ('  const uint64_t generation = old.generation;',
         '  const uint64_t generation = old.generation + 1;'),),
    # State that only the code has: the selected stream, the order of the copies and the tenant of a tail.
    'frontier-copy-selects-donor': (COPIES,
        ('~Reselect() { engine.SelectStream(slot); }',
         '~Reselect() {}'),),
    'twin-copy-selects-donor': (COPIES,
        ('  engine_.SelectStream(state.slot);\n  if (!tokens) return false;',
         '  if (!tokens) return false;'),),
    'header-copy-selects-donor': (COPIES,
        ('  engine_.SelectStream(state.slot);\n  if (!tokens) return;',
         '  if (!tokens) return;'),),
    'header-copy-is-cold': (COPIES,
        ('  state.cold_plan = false;\n  state.from_checkpoint = true;',
         '  state.from_checkpoint = true;'),),
    'shared-copy-before-longer-twin': (COPIES,
        ('point.addons != RequestAddons(request) || tokens <= over) return false;',
         'point.addons != RequestAddons(request) || tokens > over + 64) return false;'),),
    'no-start-point': (OPEN,
        ('    SaveCheckpoint(owned, CheckpointKind::Start, hit.replay, owned.tail_guarded);',
         '    {}'),),
    'end-evicts-base': (SLOTS,
        ('kind == CheckpointKind::End && !cut && checkpoints_.DisplacesBase(',
         'kind == CheckpointKind::Start && !cut && checkpoints_.DisplacesBase('),),
    'tail-of-another-tenant': (SLOTS,
        ('request.cache_control == "auto" && held->tenant == request.tenant &&\n         held->addons',
         'request.cache_control == "auto" &&\n         held->addons'),),
    # The order of the decisions of one disk-stage poll.
    'stage-rope-tenant': (DISK,
        ('    if (!DiskKeepsRope(query.policy)) return {StageState::None, 0, "rope"};\n',
         ''),),
    'stage-below-floor': (DISK,
        ('    if (meta->key.size() <= floor) return {StageState::None, meta->key.size(), "floor"};\n',
         ''),),
    'stage-second-read': (DISK,
        ('    if (auto held = disk_.PollStaged(query.key, query.policy, compact_, floor, fits)) return *held;\n',
         ''),),
    'stage-short-read-first': (DISK,
        ('    if (pending && pending->key.size() > floor &&',
         '    if (pending && pending->key.size() > 9999 &&'),),
    'stage-stuck-writer': (DISK,
        ('compact_, fits, kPendingSeconds);',
         'compact_, fits, 1e9);'),),
    'stage-admit-first': (DISK,
        ('    if (meta->key.size() <= floor) return {StageState::None, meta->key.size(), "floor"};\n    const StageAdmit admitted = admit(*meta);\n',
         '    const StageAdmit admitted = admit(*meta);\n    if (meta->key.size() <= floor) return {StageState::None, meta->key.size(), "floor"};\n'),),
    'stage-silent-floor': (DISK,
        ('floor ? "floor" : "nostate"',
         '"nostate"'),),
    'take-below-host': (DISK,
        ('    if (!ready.snapshot || ready.meta.key.size() <= beat) return {};',
         '    if (!ready.snapshot) return {};'),),
    'stage-without-tier': (DISK,
        ('    if (!Enabled()) return {StageState::None, 0, "off"};\n',
         ''),),
    'stage-ignores-refusal': (DISK,
        ('    if (admitted.refused) return',
         '    if (meta->key.empty()) return'),),
    'stage-ignores-wait': (DISK,
        ('    if (admitted.wait) return',
         '    if (meta->key.empty()) return'),),
    'stage-takes-unfit-state': (DISK,
        ('const auto fits = [&](const StateMeta& m) { return DiskStateFits(m, query); };',
         'const auto fits = [&](const StateMeta& m) { return !m.key.empty(); };'),),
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


def exercise(name, wires, sanitizer):
    part = name if name in PARTS else 'stage' if MUTANTS[name][0] == DISK else 'session'
    with tempfile.TemporaryDirectory(prefix=f'batch-session-{name}-') as folder:
        root = Path(folder).resolve()
        if root.is_relative_to(REPO):
            raise ValueError('Set TMPDIR to a directory outside this checkout.')
        shutil.copytree(REPO / 'engine', root / 'engine')
        if name != part:
            mutate(root, name)
        program = root / 'driver'
        build(part, root, program, sanitizer)
        result = run(program, wires[part])
    if name == part and result.returncode == 0 and result.stdout.startswith('PASS '):
        print(f'control {part}:', result.stdout.strip(), flush=True)
        return True
    if name != part and result.returncode == 0:
        print('SURVIVED', name, flush=True)
        return False
    mismatch = next((s for s in result.stderr.splitlines() if s.startswith('MISMATCH ')), None)
    if name != part and result.returncode == 42 and mismatch:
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
    wires = {part: encode_traces(part) for part in PARTS}
    for part in PARTS:
        exercise(part, wires, args.sanitizer)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        caught = sum(pool.map(lambda name: exercise(name, wires, args.sanitizer), names))
    print(f'{caught} of {len(names)} code mutants caught')
    return int(caught != len(names))


if __name__ == '__main__':
    sys.exit(main())
