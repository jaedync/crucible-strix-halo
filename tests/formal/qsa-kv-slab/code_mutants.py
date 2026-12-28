#!/usr/bin/env python3
"""Changes one guard at a time in a copy of engine/. The replay or the lifecycle tests must then fail.

Usage: python3 tests/formal/qsa-kv-slab/code_mutants.py [--jobs N] [--build-lock FILE] [NAME ...]

All programs compile first and run later. --build-lock names a file that is locked for the compile step only. An unchanged
copy must pass both programs. A change that does not compile is an error. Exit 0: each mutant is caught.
"""
import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from replay import FLAGS, REPO, TRACES, build, encode_traces, run

LIFECYCLE = ('qwen4_kv_lifecycle_test.cpp', 'mock_qsa_kv_slab.h', 'spill_test_helpers.h')

# name: (path under engine/, text that occurs once, new text). The replay looks for these.
MUTANTS = {
    'fixed-ple-safe-tail-off-by-one': (
        'model/flashnext/fixed_state.h',
        'if (ple_written_end > token_pos && (ple_written_end - token_pos) > kPleSafeTailRows) return -1;',
        'if (ple_written_end > token_pos && (ple_written_end - token_pos) > kPleSafeTailRows + 1) return -1;',
    ),
    'fixed-drop-fold-pending-bound': (
        'model/flashnext/fixed_state.h',
        'if (fold_rows > pending || max_pend_rows < 0 || fold_rows > size_t(max_pend_rows)) return -1;',
        'if (max_pend_rows < 0 || fold_rows > size_t(max_pend_rows)) return -1;',
    ),
    'fixed-two-bank-pend-bytes-check': (
        'model/flashnext/fixed_state.h',
        'if (required_pend_bytes > plan.pend_bytes) return false;',
        'if (size_t(fold_rows) * kPendEntryBytes > plan.pend_bytes) return false;',
    ),
    'fixed-drop-bf16-round': (
        'model/flashnext/fixed_state.h',
        'if (!round_bf16) continue;',
        'continue;',
    ),
    'retained-allow-zero-commit': (
        'runtime/retained_prefix.h',
        'if (rows <= 0 || commit < 1 || commit > rows)',
        'if (rows <= 0 || commit < 0 || commit > rows)',
    ),
    'retained-relax-replay-match': (
        'runtime/retained_prefix.h',
        'if (replay < 0 || size_t(replay) != length_ - committed_ || size_t(replay) > pending_)',
        'if (replay < 0 || size_t(replay) > length_ - committed_ || size_t(replay) > pending_)',
    ),
    'retained-truncate-past-committed': (
        'runtime/retained_prefix.h',
        'if (n < committed_) return "Truncate cannot cross committed recurrent state";',
        'if (n < window_start_) return "Truncate cannot cross committed recurrent state";',
    ),
    'spec-ple-side-keep-off-by-one': (
        'runtime/spec_span.h',
        'return k > kMaxRows ? k - kMaxRows : 0;',
        'return k > kMaxRows + 1 ? k - kMaxRows - 1 : 0;',
    ),
    'spec-gdn-side-keep-off-by-one': (
        'runtime/spec_span.h',
        'return k > kGdnRingSafeRows ? k - kGdnRingSafeRows : 0;',
        'return k > kGdnRingSafeRows + 1 ? k - kGdnRingSafeRows - 1 : 0;',
    ),
    'prefill-cut-ignores-exact': (
        'serve/prefill_batch_plan.h',
        'if (rows <= 0 || cursor >= prompt_len || exact_mode || cache_control != "auto") return rows;',
        'if (rows <= 0 || cursor >= prompt_len || cache_control != "auto") return rows;',
    ),
    'prefill-tail-cut-off-by-one': (
        'serve/prefill_batch_plan.h',
        'if (prompt_len - tail_cut <= size_t(kMaxRows)) {',
        'if (prompt_len - tail_cut < size_t(kMaxRows)) {',
    ),
    'qwen4-canon-before-overflow': (
        'runtime/qwen4_kv_pool.h',
        'const auto res = kv_pool_->AppendTokens(entry.pool_seq_id, committed_tokens, NowClock(), /*canonicalize_completed=*/false);',
        'const auto res = kv_pool_->AppendTokens(entry.pool_seq_id, committed_tokens, NowClock(), /*canonicalize_completed=*/true);',
    ),
    'qwen4-fork-skip-make-tail-private': (
        'runtime/qwen4_kv_pool.h',
        'const TailPrivateResult tail = kv_pool_->MakeTailPrivate(seq_id, NowClock());',
        'const TailPrivateResult tail{true, std::nullopt};',
    ),
    'qwen4-lifo-pick-oldest': (
        'runtime/qwen4_kv_pool.h',
        'if (slots_[i].admit_order >= max_order) {',
        'if (victim_slot < 0 || slots_[i].admit_order < max_order) {',
    ),
    'qwen4-overflow-rows-zero': (
        'runtime/qwen4_kv_pool.h',
        'if (new_pages <= prev_pages) return 0;',
        'return 0;',
    ),
    'qwen4-ckpt-mint-new-cid': (
        'runtime/qwen4_kv_pool.h',
        'const uint64_t cid = existing ? existing->checkpoint_id : ++next_ckpt_id_;',
        'const uint64_t cid = ++next_ckpt_id_; (void)existing;',
    ),
    'qwen4-ckpt-remove-keeps-links': (
        'runtime/qwen4_kv_pool.h',
        'if (other.before == cid) other.before = it->second.before;',
        '(void)other;',
    ),
    'qwen4-ckpt-remove-clears-links': (
        'runtime/qwen4_kv_pool.h',
        'if (other.before == cid) other.before = it->second.before;',
        'if (other.before == cid) other.before = 0;',
    ),
    'qwen4-ckpt-insert-keeps-later-links': (
        'runtime/qwen4_kv_pool.h',
        'if (const uint64_t later = StoredCheckpointAt(child)) ckpt_store_.at(later).before = cid;',
        'if (StoredCheckpointAt(child)) continue;',
    ),
    'qwen4-ckpt-insert-has-no-link': (
        'runtime/qwen4_kv_pool.h',
        '      before = StoredCheckpointAt(at);',
        '      if (StoredCheckpointAt(at)) break;',
    ),
    'qwen4-ckpt-drop-least-recent': (
        'runtime/qwen4_kv_pool.h',
        'if (victim && cost >= least) continue;',
        'if (victim) continue;',
    ),
    'qwen4-ckpt-cost-ignores-age': (
        'runtime/qwen4_kv_pool.h',
        'double(ckpt_saves_ - entry.last_use + 1);',
        '1.0;',
    ),
    'qwen4-ckpt-cost-ignores-ends': (
        'runtime/qwen4_kv_pool.h',
        'double(kHalfCostTokens + entry.to_end) /',
        'double(kHalfCostTokens) /',
    ),
    'qwen4-grow-bind-before-canon': (
        'runtime/qwen4_kv_pool.h',
        '    if (written && entry.sharing == SlotSharingPolicy::Auto && prev_tokens / kKvPageTokens',
        '    BindIfChanged(slot, entry, kv_pool_->GetPageTableView(entry.pool_seq_id));\n'
        '    entry.bound_generation = kv_pool_->GetPageTableView(entry.pool_seq_id).mapping_generation + 1;\n'
        '    if (written && entry.sharing == SlotSharingPolicy::Auto && prev_tokens / kKvPageTokens',
    ),
    'pool-can-admit-drop-cold-matched': (
        'runtime/kv_page_pool.h',
        'counts_.cold_cached_pages - plan.cold_matched_pages',
        'counts_.cold_cached_pages',
    ),
    'pool-shrink-drop-spilling-outside': (
        'runtime/kv_page_pool_segments.h',
        'return uint64_t(counts_.active_unique_pages) + uint64_t(spilling_outside_tail) <= uint64_t(remaining_cap);',
        'return uint64_t(counts_.active_unique_pages) <= uint64_t(remaining_cap);',
    ),
    'pool-fork-drop-deferred-guard': (
        'runtime/kv_page_pool.h',
        'if (it->second.block_hashes.size() < it->second.tokens.size() / kKvPageTokens) return false;',
        'if (false && it->second.block_hashes.size() < it->second.tokens.size() / kKvPageTokens) return false;',
    ),
    'pool-idle-ignores-cold-pages': (
        'runtime/kv_page_pool_segments.h',
        'return room >= tail.pages_active + tail.pages_cold - tail.pages_expired;',
        'return room >= tail.pages_active;',
    ),
    'pool-shrink-evicts-the-tail': (
        'runtime/kv_page_pool_segments.h',
        'evict_from(pid, allow_spill_cold);',
        'evict_from(pid, /*any_cold=*/true);',
    ),
    'pool-shrink-takes-usable-before-expired': (
        'runtime/kv_page_pool_segments.h',
        'while (!evicted && expired_cold_pages_ > 0 && next_expired < seg_begin)',
        'while (false && !evicted && expired_cold_pages_ > 0 && next_expired < seg_begin)',
    ),
    'pool-shrink-takes-unproven-first': (
        'runtime/kv_page_pool_segments.h',
        'EvictOneColdLeaf(clock, /*allow_spill=*/false, EvictOrder::LeastRecentlyUsed)',
        'EvictOneColdLeaf(clock, /*allow_spill=*/false)',
    ),
    'pool-cold-move-not-copied': (
        'runtime/kv_page_pool_segments.h',
        '    RelocateColdPage(src_pid, dst_pid);\n    res.relocations.push_back(PageRelocationDesc{src_pid, dst_pid, kKvPageTokens});',
        '    RelocateColdPage(src_pid, dst_pid);',
    ),
    'pool-cold-move-drop-node-page-id': (
        'runtime/kv_page_pool_segments.h',
        '  dst = src;\n  nodes_[dst.tree_node].page_id = dst_pid;',
        '  dst = src;',
    ),
    'pool-evict-list-appends': (
        'runtime/kv_page_pool.h',
        'if (!leaves.empty() && nodes_[leaves.back()].last_use > node.last_use) {',
        'if (false && !leaves.empty() && nodes_[leaves.back()].last_use > node.last_use) {',
    ),
    'pool-releases-share-one-use': (
        'runtime/kv_page_pool.h',
        '    ++use_clock_;\n',
        '',
    ),
    'pool-stranded-ignores-later-checkpoints': (
        'runtime/kv_page_pool_segments.h',
        'nodes_[id].reach_mark != reach_scan_; id = nodes_[id].parent) {',
        'nodes_[id].reach_mark != reach_scan_; id = kInvalidTreeNode) {',
    ),
    'pool-stranded-trusts-lost-checkpoints': (
        'runtime/kv_page_pool_segments.h',
        'if (node.gdp_checkpoint && stored(node.gdp_checkpoint->checkpoint_id)) reach(id);',
        'if (node.gdp_checkpoint) reach(id);',
    ),
    'pool-stranded-skips-aged-pages': (
        'runtime/kv_page_pool_segments.h',
        'if (page.state != PageState::ColdCached || nodes_[page.tree_node].reach_mark == reach_scan_) continue;',
        'if (page.state != PageState::ColdCached || page.expired || nodes_[page.tree_node].reach_mark == reach_scan_) continue;',
    ),
    'qwen4-stranded-trusts-lost-checkpoints': (
        'runtime/qwen4_kv_pool.h',
        '[this](uint64_t id) { return ckpt_store_.contains(id); }',
        '[](uint64_t) { return true; }',
    ),
    'pool-stranded-keeps-its-use': (
        'runtime/kv_page_pool_segments.h',
        '    node.last_use = 0;\n',
        '',
    ),
    'pool-stranded-stays-proven': (
        'runtime/kv_page_pool_segments.h',
        '    node.proven = false;\n',
        '',
    ),
    'pool-pin-keeps-expired': (
        'runtime/kv_page_pool.h',
        '      ClearColdAge(node.page_id);\n      page.state = PageState::Active;',
        '      page.state = PageState::Active;',
    ),
    'pool-attach-keeps-parent-in-eviction-list': (
        'runtime/kv_page_pool.h',
        '      RemoveFromEvictionList(parent_node);\n      nodes_[parent_node].children.push_back(node_id);',
        '      nodes_[parent_node].children.push_back(node_id);',
    ),
    'pool-restore-drop-pin-parent': (
        'runtime/kv_page_pool.h',
        'if (pin_parent) PinTreeNodeActive(parent, /*promote=*/false);',
        'if (false && pin_parent) PinTreeNodeActive(parent, /*promote=*/false);',
    ),
    'pool-release-forward-order': (
        'runtime/kv_page_pool.h',
        'for (auto rit = page_ids.rbegin(); rit != page_ids.rend(); ++rit) {',
        'for (auto rit = page_ids.begin(); rit != page_ids.end(); ++rit) {',
    ),
    'pool-reloc-drop-node-page-id': (
        'runtime/kv_page_pool_segments.h',
        '  if (dst.tree_node != kInvalidTreeNode) {\n    nodes_[dst.tree_node].page_id = dst_pid;\n  }',
        '',
    ),
    'sampling-drop-think-limit': (
        'runtime/sampling.h',
        'if (phase == Phase::Thinking && think_moe_top_k && think_moe_top_k != native)',
        'if (false && phase == Phase::Thinking && think_moe_top_k && think_moe_top_k != native)',
    ),
    'sampling-cuts-at-native-width': (
        'runtime/sampling.h',
        'if (phase == Phase::Thinking && think_moe_top_k && think_moe_top_k != native)',
        'if (phase == Phase::Thinking && think_moe_top_k)',
    ),
    'slab-keeps-old-page-tables': (
        'runtime/qsa_kv_slab.h',
        'for (auto& pages : host_slot_pages_) pages.clear();',
        '',
    ),
    'slab-keeps-slots-without-memory': (
        'runtime/qsa_kv_slab.h',
        '    max_slots_ = 0;\n    allocated_segs_ = 0;',
        '    allocated_segs_ = 0;',
    ),
    'qwen4-stop-waits-for-promotion': (
        'runtime/qwen4_kv_pool.h',
        'if (entry.active && entry.sharing != SlotSharingPolicy::Bypass) entry.sharing = SlotSharingPolicy::SharingStopped;',
        'if (entry.active && entry.sharing != SlotSharingPolicy::Bypass) entry.sharing = SlotSharingPolicy::PdPendingPromote;',
    ),
    'qwen4-promote-ends-a-stop': (
        'runtime/qwen4_kv_pool.h',
        'if (entry.active && entry.sharing == SlotSharingPolicy::PdPendingPromote) entry.sharing',
        'if (entry.active && entry.sharing != SlotSharingPolicy::Bypass) entry.sharing',
    ),
}

# The replay has no failing device or disk call, so the lifecycle tests look for these.
LIFECYCLE_MUTANTS = {
    'qwen4-ckpt-relink-passes-nearest': (
        'runtime/qwen4_kv_pool.h',
        '        else after.push_back(child);',
        '        after.push_back(child);',
    ),
    # The prompts of the traces are short, so this change moves a cost by 6% or less there. The tests have long prompts.
    'qwen4-ckpt-ends-pass-branch': (
        'runtime/qwen4_kv_pool.h',
        'if (earlier.continued != 1) break;',
        '',
    ),
    'retained-old-field-rule': (
        'runtime/retained_prefix.h',
        'if (window_start > committed || committed > length || length - committed > pending) return false;',
        'if (committed > length || window_start > length || pending > length) return false;',
    ),
    'qwen4-checkpoint-not-pinned': (
        'runtime/qwen4_kv_pool.h',
        'if (cid == newest || CheckpointInUse(cid)) continue;',
        'if (cid == newest) continue;',
    ),
    'qwen4-lost-checkpoint-is-silent': (
        'runtime/qwen4_kv_pool.h',
        'throw std::logic_error("the slot has lost its matched recurrent checkpoint");',
        'return;',
    ),
    'qwen4-open-loads-the-checkpoint-too': (
        'runtime/qwen4_kv_pool.h',
        'if (best_ckpt_id != 0) TouchCheckpoint(best_ckpt_id);',
        'if (best_ckpt_id != 0) RestoreSlotRecurrentCheckpoint(slot);',
    ),
    'qwen4-release-binds-shared-blocks': (
        'runtime/qwen4_kv_pool.h',
        'if (keep_in_cache) ShareWrittenBlocks(entry, written_tokens);',
        'if (keep_in_cache) CanonicalizeCompleted(slot, written_tokens);',
    ),
    'qwen4-finalize-before-free': (
        'runtime/qwen4_kv_pool.h',
        '    slab_.FreeKvSegment(*ret);\n    if (!kv_pool_->FinalizeShrinkTailSegment(*ret))',
        '    const bool dropped = kv_pool_->FinalizeShrinkTailSegment(*ret);\n    slab_.FreeKvSegment(*ret);\n    if (!dropped)',
    ),
    'qwen4-shrink-writes-before-it-binds': (
        'runtime/qwen4_kv_pool.h',
        '    for (const auto& rel : sr.relocations) {',
        '    SpillEvictedPages(clk);\n    for (const auto& rel : sr.relocations) {',
    ),
    'qwen4-failed-spill-keeps-checkpoints': (
        'runtime/qwen4_kv_pool.h',
        '    } catch (...) {\n      ReclaimEvictedCheckpoints();\n      throw;',
        '    } catch (...) {\n      throw;',
    ),
    'qwen4-grow-ignores-final-pages': (
        'runtime/qwen4_kv_pool.h',
        '|| final_pages > kv_pool_->MaxTotalPages()) {',
        '|| (false && final_pages > kv_pool_->MaxTotalPages())) {',
    ),
    'qwen4-grow-ends-at-current-size': (
        'runtime/qwen4_kv_pool.h',
        'final_pages > kv_pool_->MaxTotalPages()',
        'final_pages > kv_pool_->TotalPages()',
    ),
    'qwen4-append-counts-output-twice': (
        'runtime/qwen4_kv_pool.h',
        '      entry.generated_tokens = 0;\n',
        '',
    ),
    'qwen4-fork-after-append': (
        'runtime/qwen4_kv_pool.h',
        'return !src.decoded && src.written_tokens',
        'return src.generated_tokens == 0 && src.written_tokens',
    ),
    'qwen4-fork-refuses-late': (
        'runtime/qwen4_kv_pool.h',
        'if (open_tail && kv_pool_->AllocatableFreePages() == 0 && kv_pool_->Counts().cold_cached_pages == 0) return false;',
        '',
    ),
    'spill-failed-page-stays': (
        'runtime/kv_spill_policy.h',
        '      pool.CompleteSpill(item.page_id, false);\n      throw;',
        '      throw;',
    ),
    'spill-pages-behind-a-failure-stay': (
        'runtime/kv_spill_policy.h',
        'for (const auto& rest : items.subspan(i + 1)) pool.CompleteSpill(rest.page_id, false);',
        '',
    ),
    'spill-wait-ignores-retiring-segment': (
        'runtime/kv_spill_policy.h',
        'pool.HasRetiringSegment() ? pool.MaxTotalPages() : counts.total_pages;',
        'counts.total_pages;',
    ),
}


ALL = {**{name: ('conformance', *change) for name, change in MUTANTS.items()},
       **{name: ('lifecycle', *change) for name, change in LIFECYCLE_MUTANTS.items()}}
QUICK = ('-O0', '-g0')  # a mutant needs a short build and no debug data
CONTROLS = ('control-conformance', 'control-lifecycle')


def write_tree(name, root):
    engine = root / 'engine'
    shutil.copytree(REPO / 'engine', engine,
                    ignore=shutil.ignore_patterns('*.cpp', '*.hip', '*.comp', '*.spv', '*.py', '*.o'))
    (root / 'tests').mkdir()
    for file in LIFECYCLE:
        shutil.copy(REPO / 'tests' / file, root / 'tests')
    if name in CONTROLS:
        return name.removeprefix('control-')
    program, rel, old, new = ALL[name]
    text = (engine / rel).read_text()
    if text.count(old) != 1:
        raise RuntimeError(f'{name}: the old text occurs {text.count(old)} times in {rel}')
    (engine / rel).write_text(text.replace(old, new, 1))
    return program


def compile_program(program, root):
    if program == 'conformance':
        build('conformance.cpp', root / program, root / 'engine', sanitize=False, flags=QUICK)
        return
    source = root / 'tests' / LIFECYCLE[0]
    subprocess.run(['g++', *FLAGS, *QUICK, '-UNDEBUG', '-DQWEN4_MODEL_TARGET=1', str(source), '-o', str(root / program)], check=True)


def run_program(program, root):
    if program == 'conformance':
        (root / 'scratch').mkdir()
        return run(root / program, TRACES, root / 'scratch')
    return subprocess.run([str(root / program)], timeout=600, check=False, capture_output=True, text=True)


def first_failure(result):
    lines = (result.stderr + '\n' + result.stdout).splitlines()
    found = [line for line in lines if 'MISMATCH' in line or line.startswith('FAIL') or 'what()' in line]
    return found[0].strip() if found else f'exit {result.returncode}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', metavar='NAME')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--build-lock', default=os.devnull)
    options = parser.parse_args()
    names = options.names or list(ALL)
    missed = []
    with tempfile.TemporaryDirectory(prefix='fv4-mutants.', dir=os.environ.get('TMPDIR', Path.home() / '.cache')) as folder, \
         ThreadPoolExecutor(options.jobs) as pool:
        roots = {name: Path(folder) / name for name in (*CONTROLS, *names)}
        with open(options.build_lock, 'a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            programs = {name: write_tree(name, root) for name, root in roots.items()}
            compiled = pool.map(lambda name: compile_program(programs[name], roots[name]), roots)
            for path in TRACES:
                encode_traces(path)  # once here, so the threads below share the result
            list(compiled)
        results = pool.map(lambda name: run_program(programs[name], roots[name]), roots)
        for name, result in zip(roots, results):
            failed = result.returncode != 0
            if name in CONTROLS and failed:
                print(f'{name} fails without a change: {first_failure(result)}', file=sys.stderr)
                return 2
            if name in CONTROLS:
                continue
            print(f'{"caught" if failed else "MISSED"} {name}: {first_failure(result) if failed else "all checks pass"}', flush=True)
            if not failed:
                missed.append(name)
    print(f'\n{len(names) - len(missed)} of {len(names)} code mutants caught', flush=True)
    return 1 if missed else 0


if __name__ == '__main__':
    sys.exit(main())
