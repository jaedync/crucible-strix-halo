#!/usr/bin/env python3
"""Mutates one guard at a time in a copy of engine/. The conformance replay or host tests must catch every mutant.

Usage: python3 tests/formal/hy41-paged-kv/code_mutants.py [--jobs N] [--build-lock FILE] [NAME ...]

All programs compile first (under --build-lock if provided) and run in parallel. An unchanged control
must pass. Any mutant that fails to compile is an error. Exit 0: 100% of mutants caught.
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

from replay import FLAGS, HERE, REPO, build, run

HOST_TEST = 'tests/hy4flash/test_hy4flash_paged_kv.cc'
HOST_TEST_HEADER = 'tests/spill_test_helpers.h'
STORE = 'runtime/host_checkpoint_store.h'
POOL = 'runtime/kv_page_pool.h'
SEGMENTS = 'runtime/kv_page_pool_segments.h'
EVICTION = 'runtime/kv_page_pool_eviction.h'
CONTROLLER = 'runtime/kv_segment_controller.h'

# name: (program, path under engine/, exact single-occurrence old text, replacement text)
MUTANTS = {
    'hy4-bind-mutate-before-upload': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        '    if (first < end) {\n'
        '      Upload(const_cast<int32_t*>(b.device.page_ids) + first, next.data() + first,\n'
        '             (end - first) * sizeof(int32_t));\n'
        '      std::copy(next.begin() + std::ptrdiff_t(first), next.begin() + std::ptrdiff_t(end),\n'
        '                b.gpu_ids.begin() + std::ptrdiff_t(first));\n'
        '    }',
        '    if (first < end) {\n'
        '      std::copy(next.begin() + std::ptrdiff_t(first), next.begin() + std::ptrdiff_t(end),\n'
        '                b.gpu_ids.begin() + std::ptrdiff_t(first));\n'
        '      Upload(const_cast<int32_t*>(b.device.page_ids) + first, b.gpu_ids.data() + first,\n'
        '             (end - first) * sizeof(int32_t));\n'
        '    }',
    ),
    'hy4-set-segment-no-rollback': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        '    } catch (...) {\n'
        '      for (int s = 0; s < geom_.num_sources; ++s) {\n'
        '        host_.kv[s][id] = prev_kv[s];\n'
        '        host_.index[s][id] = prev_index[s];\n'
        '      }\n'
        '      throw;\n'
        '    }',
        '    } catch (...) {\n'
        '      throw;\n'
        '    }',
    ),
    'hy4-drop-policy-in-tenant': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        'if (!policy.empty()) hash.Update(reinterpret_cast<const uint8_t*>(policy.data()), policy.size());',
        '(void)policy;',
    ),
    'hy4-bypass-uses-policy-tenant': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        'out.effective_tenant = cache_control == "bypass" ? BypassTenant() : PolicyTenant(tenant, policy);',
        'out.effective_tenant = PolicyTenant(tenant, policy);',
    ),
    'hy4-drop-image-safe-in-prefix': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        'return image.offset >= 0 && size_t(image.offset) < n && image.end > int(n);',
        '(void)image; (void)n; return false;',
    ),
    'hy4-drop-exact-mid-prompt-guard': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        '(exact_ && n < view->token_count) || !prefix.Safe(n)',
        '(false && exact_ && n < view->token_count) || !prefix.Safe(n)',
    ),
    'hy4-drop-written-tokens-guard': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        'storage_.FindSlot(seq) != slot || n != WrittenTokens(seq) ||',
        'storage_.FindSlot(seq) != slot || (false && n != WrittenTokens(seq)) ||',
    ),
    'hy4-drop-history-match-guard': (
        'host',
        'ffi/hy4flash_paged_kv.h',
        '!prefix.Safe(n) || !device_.HistoryMatches(slot, ids)) return false;',
        '!prefix.Safe(n)) return false;',
    ),
    'hy4-drop-canhit-refresh-guard': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        'control != "bypass" && control != "refresh";',
        'control != "bypass";',
    ),
    'hy4-drop-exact-in-spill-id': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        '+ "|exact=" +\n        std::to_string(o.exact_mode);',
        '+ "|exact=0";',
    ),
    'hy4-make-tail-private-skip-copy': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        'device_.CopyPageRows(copy->dst_page_id, copy->src_page_id, int(copy->partial_len));',
        '(void)copy;',
    ),
    'hy4-refresh-not-upgraded': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        '    if (refresh && SpillStore()) checkpoints_.Upgraded().insert(id);\n',
        '',
    ),
    'hy4-reload-drops-tail': (
        'conformance',
        'ffi/hy4flash_paged_kv.h',
        'const auto* keep = best.tail ? &**best.tail : nullptr;',
        'const typename std::remove_reference_t<decltype(entries)>::value_type* keep = nullptr;',
    ),
    'coord-admit-drop-match-check': (
        'conformance',
        'runtime/paged_kv_coordinator.h',
        '    const auto normalize_plan = [&] {\n'
        '      if (plan.matched_nodes.size() < matched / kKvPageTokens) {\n'
        '        matched = 0;\n'
        '        pool_.TruncatePrefixPlan(plan, 0, prompt_ids.size());\n'
        '      }\n'
        '    };',
        '    const auto normalize_plan = [&] {};',
    ),
    'coord-admit-restore-false-no-reopen': (
        'conformance',
        'runtime/paged_kv_coordinator.h',
        '    if (matched > 0 && !restore_checkpoint()) {\n'
        '      matched = 0;\n'
        '      if (admit.matched_prefix_pages > 0) {',
        '    if (matched > 0 && !restore_checkpoint()) {\n'
        '      matched = 0;\n'
        '      if (false && admit.matched_prefix_pages > 0) {',
    ),
    'coord-admit-reset-wait-deadline': (
        'conformance',
        'runtime/paged_kv_coordinator.h',
        'WaitForAdmissionSpills(pool_, *SpillStore(), plan, [this] { DrainSpillCompletions(); }, wait_deadline)) {',
        'WaitForAdmissionSpills(pool_, *SpillStore(), plan, [this] { DrainSpillCompletions(); }, std::chrono::steady_clock::now() + admission_wait_budget_)) {',
    ),
    'coord-ensure-drop-max-pool-cap': (
        'conformance',
        'runtime/paged_kv_coordinator.h',
        'if (KvPagePool::PagesForTokens(SequencePoolTokenCount(seq_id) + next_tokens) > pool_.MaxTotalPages()) {',
        'if (false && KvPagePool::PagesForTokens(SequencePoolTokenCount(seq_id) + next_tokens) > pool_.MaxTotalPages()) {',
    ),
    'coord-commit-drop-max-pool-cap': (
        'conformance',
        'runtime/paged_kv_coordinator.h',
        'if (KvPagePool::PagesForTokens(size_t(prev_tokens) + committed.size()) > pool_.MaxTotalPages()) {',
        'if (false && KvPagePool::PagesForTokens(size_t(prev_tokens) + committed.size()) > pool_.MaxTotalPages()) {',
    ),
    'coord-canon-ignore-written': (
        'host',
        'runtime/paged_kv_coordinator.h',
        'const size_t blocks = std::min(completed_blocks, WrittenTokens(seq_id) / kKvPageTokens);',
        'const size_t blocks = completed_blocks;',
    ),
    'coord-commit-skip-overflow-copy': (
        'conformance',
        'runtime/paged_kv_coordinator.h',
        'if (rows > 0) storage_.CopyOverflowToPage(slot, next.page_ids[prev_pages], rows);',
        '(void)rows;',
    ),
    'pool-key-without-ancestors': (
        'conformance',
        'runtime/kv_page_pool_types.h',
        '  sha.Update(parent_hash.data(), parent_hash.size());\n  HashLittleEndian32(',
        '  (void)parent_hash;\n  HashLittleEndian32(',
    ),
    'pool-shrink-keeps-grandchildren': (
        'conformance',
        'runtime/kv_page_pool_segments.h',
        '    while (!nodes_[id].children.empty()) id = nodes_[id].children.back();\n',
        '    while (!nodes_[id].children.empty()) {\n'
        '      id = nodes_[id].children.back();\n'
        '      if (!nodes_[id].children.empty()) return;\n'
        '    }\n',
    ),
    # The eviction order of cold pages (#375).
    'pool-leaf-goes-last': (
        'conformance',
        POOL,
        'if (!leaves.empty() && nodes_[leaves.back()].last_use > node.last_use) {',
        'if (false && !leaves.empty()) {',
    ),
    'pool-release-keeps-stamp': (
        'conformance',
        POOL,
        '    ++use_clock_;\n',
        '',
    ),
    'pool-reload-keeps-use': (
        'conformance',
        POOL,
        '    RestartUse(parent);  // Before the pin, which would give the parent alone a new use.\n',
        '',
    ),
    'pool-reload-uses-parent-only': (
        'conformance',
        POOL,
        'for (uint32_t up = node_id; up != kInvalidTreeNode && nodes_[up].last_use < use_clock_; up = nodes_[up].parent) {',
        'for (uint32_t up = node_id; up == node_id; up = kInvalidTreeNode) {',
    ),
    'pool-attach-keeps-use': (
        'conformance',
        POOL,
        '    RestartUse(it->second);\n',
        '',
    ),
    'pool-attach-keeps-expiry': (
        'conformance',
        POOL,
        '    RestartColdAge(it->second);  // A resume can use these pages again.\n',
        '',
    ),
    # Contraction and the scan for stranded pages (#297).
    'pool-shrink-evicts-cold-tail': (
        'conformance',
        SEGMENTS,
        'for (int32_t pid = seg_begin; pid < seg_end; ++pid) evict_from(pid, allow_spill_cold);',
        'for (int32_t pid = seg_begin; pid < seg_end; ++pid) evict_from(pid, true);',
    ),
    'pool-shrink-expired-last': (
        'conformance',
        SEGMENTS,
        '    while (!evicted && expired_cold_pages_ > 0 && next_expired < seg_begin)',
        '    if (reason != ShrinkReason::Idle) {\n'
        '      evicted = EvictOneColdLeaf(clock, /*allow_spill=*/false, EvictOrder::LeastRecentlyUsed).evicted;\n'
        '    }\n'
        '    while (!evicted && expired_cold_pages_ > 0 && next_expired < seg_begin)',
    ),
    'pool-contraction-unproven-first': (
        'conformance',
        SEGMENTS,
        'EvictOneColdLeaf(clock, /*allow_spill=*/false, EvictOrder::LeastRecentlyUsed)',
        'EvictOneColdLeaf(clock, /*allow_spill=*/false, EvictOrder::UnprovenFirst)',
    ),
    'pool-allocation-by-use': (
        'conformance',
        POOL,
        'EvictOrder order = EvictOrder::UnprovenFirst);',
        'EvictOrder order = EvictOrder::LeastRecentlyUsed);',
    ),
    # The price of a leaf after a partial state on its path (#714).
    'pool-price-ignores-partial-rows': (
        'conformance',
        EVICTION,
        '        rows = std::min(rows, distance * kKvPageTokens - state.suffix.size());\n',
        '',
    ),
    'pool-price-ignores-partial-pages': (
        'conformance',
        EVICTION,
        '      exclusive = std::min(exclusive, distance);\n',
        '',
    ),
    'pool-price-ignores-suffix': (
        'conformance',
        EVICTION,
        '          std::equal(state.suffix.begin(), state.suffix.end(), nodes_[path[distance - 1]].tokens.begin())) {',
        '          true) {',
    ),
    'pool-price-ignores-page-key': (
        'conformance',
        EVICTION,
        '      if (*state.node != path[distance]) continue;\n',
        '',
    ),
    'seg-price-forgets-tails': (
        'conformance',
        CONTROLLER,
        '        if (entry.last_full_key) {\n',
        '        if (false && entry.last_full_key) {\n',
    ),
    'pool-shrink-forgets-binding': (
        'conformance',
        SEGMENTS,
        'for (size_t at = ends[tail_page]; at < ends[tail_page + 1]; ++at) {',
        'for (size_t at = ends[tail_page] + 1; at < ends[tail_page + 1]; ++at) {',
    ),
    'pool-shrink-forgets-remap': (
        'conformance',
        SEGMENTS,
        '      if (seq->mapping_generation <= generation_before) res.remapped_seq_ids.push_back(seq->request_id);\n',
        '      (void)generation_before;\n',
    ),
    'pool-idle-ignores-room': (
        'conformance',
        SEGMENTS,
        '  return room >= tail.pages_active + tail.pages_cold - tail.pages_expired;',
        '  return room + 1 > 0;',
    ),
    'pool-idle-keeps-tail-with-cold-page': (
        'conformance',
        SEGMENTS,
        '  return room >= tail.pages_active + tail.pages_cold - tail.pages_expired;',
        '  return tail.pages_cold == tail.pages_expired && room >= tail.pages_active;',
    ),
    'pool-cold-move-keeps-node': (
        'conformance',
        SEGMENTS,
        '  nodes_[dst.tree_node].page_id = dst_pid;\n  src = PageDesc{};',
        '  src = PageDesc{};',
    ),
    'pool-cold-move-not-copied': (
        'conformance',
        SEGMENTS,
        '    RelocateColdPage(src_pid, dst_pid);\n'
        '    res.relocations.push_back(PageRelocationDesc{src_pid, dst_pid, kKvPageTokens});',
        '    RelocateColdPage(src_pid, dst_pid);',
    ),
    'pool-stranded-marks-own-page': (
        'conformance',
        SEGMENTS,
        '    for (; id != kInvalidTreeNode && nodes_[id].reach_mark != reach_scan_; id = nodes_[id].parent) {\n'
        '      nodes_[id].reach_mark = reach_scan_;\n'
        '    }',
        '    nodes_[id].reach_mark = reach_scan_;',
    ),
    'pool-stranded-forgets-payloads': (
        'conformance',
        SEGMENTS,
        'if (node.gdp_checkpoint && stored(node.gdp_checkpoint->checkpoint_id)) reach(id);',
        '(void)stored;',
    ),
    'pool-stranded-skips-aged': (
        'conformance',
        SEGMENTS,
        'if (page.state != PageState::ColdCached || nodes_[page.tree_node].reach_mark == reach_scan_) continue;',
        'if (page.state != PageState::ColdCached || page.expired || nodes_[page.tree_node].reach_mark == reach_scan_) continue;',
    ),
    'pool-stranded-keeps-use': (
        'conformance',
        SEGMENTS,
        '    node.last_use = 0;\n',
        '',
    ),
    'pool-stranded-keeps-tier': (
        'conformance',
        SEGMENTS,
        '    node.proven = false;\n',
        '',
    ),
    'seg-stranded-scan-with-disk': (
        'conformance',
        CONTROLLER,
        'spill_store_ ? std::nullopt : checkpoints_.OffGridNodes()',
        'checkpoints_.OffGridNodes()',
    ),
    'seg-stranded-forgets-tails': (
        'conformance',
        CONTROLLER,
        'pool_.ExpireStrandedPages(ElapsedSeconds(), *off_grid,',
        'pool_.ExpireStrandedPages(ElapsedSeconds(), {},',
    ),
    'pool-fork-drop-ref-inc': (
        'conformance',
        'runtime/kv_page_pool.h',
        '      PageDesc& desc = pages_[static_cast<size_t>(page_id)];\n'
        '      ++desc.active_ref;',
        '      PageDesc& desc = pages_[static_cast<size_t>(page_id)];',
    ),
    'spill-failed-page-stays': (
        'conformance',
        'runtime/kv_spill_policy.h',
        '      pool.CompleteSpill(item.page_id, false);\n      throw;',
        '      throw;',
    ),
    'seg-storegrid-skip-evict': (
        'conformance',
        STORE,
        '    EvictFor(grid_entry_bytes_, budget, place, pinned, protected_off);',
        '    (void)pinned; (void)protected_off;',
    ),
    'store-tail-skip-evict': (
        'conformance',
        STORE,
        'EvictFor(charge, std::max(cache_budget_bytes_, 2 * charge), PlaceAfter(last_full_key, ids));',
        '(void)charge; (void)last_full_key; (void)ids;',
    ),
    'store-half-budget': (
        'conformance',
        STORE,
        'while (TotalBytes() + bytes > budget) {',
        'while (TotalBytes() + bytes > budget / 2) {',
    ),
    'store-grid-floor': (
        'conformance',
        STORE,
        'std::max<size_t>(cache_budget_bytes_, 4 * grid_entry_bytes_)',
        'std::max<size_t>(cache_budget_bytes_, grid_entry_bytes_)',
    ),
    'store-tail-floor': (
        'conformance',
        STORE,
        'std::max(cache_budget_bytes_, 2 * charge)',
        'std::max(cache_budget_bytes_, charge)',
    ),
    'store-optional-over-budget': (
        'conformance',
        STORE,
        '    if (optional && TotalBytes() + grid_entry_bytes_ > budget) return false;\n',
        '    (void)optional;\n',
    ),
    'store-pinned-ignored': (
        'conformance',
        STORE,
        '!c.grid_id || std::find(pinned.begin(), pinned.end(), c.grid_id) != pinned.end();',
        '!c.grid_id;',
    ),
    'store-protected-ignored': (
        'conformance',
        STORE,
        '&**c.off_grid == protected_off',
        '&**c.off_grid == protected_off && false',
    ),
    'store-evicts-oldest-use': (
        'conformance',
        STORE,
        'const bool cheaper = !victim || c.cost < victim->cost ||\n'
        '                             (c.cost == victim->cost && c.use.order < victim->use.order);',
        'const bool cheaper = !victim || c.use.order < victim->use.order;',
    ),
    # The victim before #491: the kind over its half of the budget first, and in it the oldest use.
    'store-split-lru': (
        'conformance',
        STORE,
        'const bool cheaper = !victim || c.cost < victim->cost ||\n'
        '                             (c.cost == victim->cost && c.use.order < victim->use.order);',
        'const bool grid_first = incoming.suffix.empty() ? off_grid_bytes_ <= budget / 2\n'
        '                                                : grid_.size() * grid_entry_bytes_ > budget / 2;\n'
        '        const auto first = [&](const Ranked& r) { return !r.off_grid == grid_first; };\n'
        '        const bool cheaper = !victim || (first(c) != first(*victim) ? first(c) : c.use.order < victim->use.order);',
    ),
    'store-tie-newest': (
        'conformance',
        STORE,
        'c.use.order < victim->use.order',
        'c.use.order > victim->use.order',
    ),
    'store-cost-ignores-age': (
        'conformance',
        STORE,
        'double(saves_ + 2 - c.use.save) / double(std::max<size_t>(1, c.bytes))',
        'double(std::max<size_t>(1, c.bytes))',
    ),
    'store-cost-ignores-bytes': (
        'conformance',
        STORE,
        'double(saves_ + 2 - c.use.save) / double(std::max<size_t>(1, c.bytes))',
        'double(saves_ + 2 - c.use.save)',
    ),
    'store-cost-ignores-end': (
        'conformance',
        STORE,
        'double(kHalfCostTokens + c.to_end)',
        'double(kHalfCostTokens)',
    ),
    'store-cost-ignores-link': (
        'conformance',
        STORE,
        'c.at.tokens - (c.before == kNone ? 0 : all[c.before].at.tokens)',
        'c.at.tokens',
    ),
    'store-rank-without-incoming': (
        'conformance',
        STORE,
        '      auto ranked = Rank(incoming);',
        '      auto ranked = Rank();',
    ),
    'store-tail-place-dropped': (
        'conformance',
        STORE,
        'EvictFor(charge, std::max(cache_budget_bytes_, 2 * charge), PlaceAfter(last_full_key, ids));',
        '(void)last_full_key; (void)ids;\n    EvictFor(charge, std::max(cache_budget_bytes_, 2 * charge), CheckpointPlace{});',
    ),
    'store-grid-place-dropped': (
        'conformance',
        STORE,
        'EvictFor(grid_entry_bytes_, budget, place, pinned, protected_off);',
        'EvictFor(grid_entry_bytes_, budget, CheckpointPlace{}, pinned, protected_off);',
    ),
    'store-half-cost-1024': (
        'conformance',
        STORE,
        'kHalfCostTokens = 2048;',
        'kHalfCostTokens = 1024;',
    ),
    'store-half-cost-4096': (
        'conformance',
        STORE,
        'kHalfCostTokens = 2048;',
        'kHalfCostTokens = 4096;',
    ),
    'store-age-offset': (
        'conformance',
        STORE,
        'double(saves_ + 2 - c.use.save)',
        'double(saves_ + 3 - c.use.save)',
    ),
    'store-erase-keeps-upgraded': (
        'conformance',
        STORE,
        '    upgraded_.erase(cid);\n',
        '',
    ),
    'store-touch-grid-dropped': (
        'conformance',
        STORE,
        'it != grid_.end()) it->second.record.use = {saves_, ++uses_};',
        'it != grid_.end()) (void)it;',
    ),
    'store-touch-tail-dropped': (
        'conformance',
        STORE,
        '    it->record.use = {saves_, ++uses_};\n',
        '',
    ),
    'store-new-record-no-link': (
        'conformance',
        STORE,
        '      record.before = ranked[ranked.back().before].id;',
        '      record.before = 0;',
    ),
    'store-save-keeps-old-links': (
        'conformance',
        STORE,
        '      if (c.record && c.at.tokens) c.record->before = c.before == kNone ? 0 : ranked[c.before].id;',
        '      (void)c;',
    ),
    'store-pass-link-drops-chain': (
        'conformance',
        STORE,
        'if (record.before == gone.id) record.before = gone.before;',
        'if (record.before == gone.id) record.before = 0;',
    ),
    'store-pass-link-skips-grid': (
        'conformance',
        STORE,
        '    for (auto& [cid, entry] : grid_) relink(entry.record);\n',
        '',
    ),
    'store-pass-link-skips-tails': (
        'conformance',
        STORE,
        '    for (auto& entry : off_grid_) relink(entry.record);\n',
        '',
    ),
    'store-prune-keeps-link': (
        'conformance',
        STORE,
        '[this](const OffGridEntry& gone) { PassLinkOn(gone.record); }',
        '[](const OffGridEntry&) {}',
    ),
    'store-replaced-payload-keeps-place': (
        'conformance',
        STORE,
        'const bool replaced = incoming.node == node && incoming.suffix.empty();',
        'const bool replaced = false && incoming.node == node;',
    ),
    'store-superseded-payload-keeps-place': (
        'conformance',
        STORE,
        'if (!meta || meta->checkpoint_id != cid || replaced) return {};',
        '(void)cid;\n    if (!meta || replaced) return {};',
    ),
    'store-link-own-page-only': (
        'conformance',
        STORE,
        'for (uint32_t page = c.at.node, up; c.before == kNone; page = up) {',
        'for (uint32_t page = c.at.node, up; false; page = up) {',
    ),
    'store-link-first-in-page': (
        'conformance',
        STORE,
        'suffix.size() <= all[last].at.suffix.size()',
        'suffix.size() >= all[last].at.suffix.size()',
    ),
    'store-link-ignores-tokens': (
        'conformance',
        STORE,
        'if (std::equal(suffix.begin(), suffix.end(), text.begin())) last = i;',
        '(void)text;\n        last = i;',
    ),
    'store-disk-link-dropped': (
        'conformance',
        STORE,
        '    LinkWithoutPages(all);\n',
        '',
    ),
    'store-disk-link-stops-at-gone': (
        'conformance',
        STORE,
        '      while (before != index.end() && !all[before->second].at.tokens) before = index.find(all[before->second].record->before);',
        '      if (before != index.end() && !all[before->second].at.tokens) before = index.end();',
    ),
    'store-shared-short-header': (
        'conformance',
        STORE,
        'if (entry.TokenCount() >= kKvPageTokens) entry.record.shared_use = ++shared_uses_;',
        'entry.record.shared_use = ++shared_uses_;',
    ),
    'hy4-shared-skip-resume': (
        'host',
        'ffi/hy4flash_paged_kv.h',
        '    checkpoints_.MarkSharedGridPrefix(seq, shared_start, out.matched_tokens);',
        '',
    ),
    'store-shared-other-tenant': (
        'conformance',
        STORE,
        'if (const auto meta = pool_.GetGdpCheckpoint(seq, tokens / kKvPageTokens - 1)) MarkSharedGrid(meta->checkpoint_id);',
        'for (const auto& [cid, e] : grid_) MarkSharedGrid(cid);',
    ),
    'store-shared-not-end': (
        'conformance',
        STORE,
        'continued != 1 || (record && record->shared_use)',
        'continued != 1',
    ),
    'store-shared-no-reserve': (
        'conformance',
        STORE,
        '      ReserveSharedStarts(ranked, budget);',
        '',
    ),
    'store-shared-double-reserve': (
        'conformance',
        STORE,
        'size_t room = budget / 4;',
        'size_t room = budget / 2;',
    ),
    'store-shared-oldest': (
        'conformance',
        STORE,
        'std::ranges::sort(shared, std::greater<>()',
        'std::ranges::sort(shared, std::less<>()',
    ),
    'store-shared-pinned': (
        'conformance',
        STORE,
        'ordinary ? ordinary : reserved;',
        'ordinary;',
    ),
    'store-shared-skip-grid': (
        'conformance',
        STORE,
        'it->second.record.shared_use = ++shared_uses_;',
        '(void)it;',
    ),
    'store-shared-skip-tail': (
        'conformance',
        STORE,
        'entry.record.shared_use = ++shared_uses_;',
        '(void)entry;',
    ),
    'store-fork-is-no-end': (
        'conformance',
        STORE,
        '      if (!end.IsEnd()) continue;',
        '      if (end.continued && !(end.record && end.record->shared_use)) continue;',
    ),
    'store-end-walk-passes-fork': (
        'conformance',
        STORE,
        'at != kNone && !all[at].IsEnd(); at = all[at].before)',
        'at != kNone; at = all[at].before)',
    ),
}

CONTROLS = ('control-conformance', 'control-host')
BUSY_RUNS = 3


def write_tree(name, root):
    engine = root / 'engine'
    shutil.copytree(REPO / 'engine', engine,
                    ignore=shutil.ignore_patterns('*.cpp', '*.hip', '*.comp', '*.spv', '*.py', '*.o'))
    tests_dir = root / 'tests/hy4flash'
    tests_dir.mkdir(parents=True)
    shutil.copy(REPO / HOST_TEST, root / HOST_TEST)
    shutil.copy(REPO / HOST_TEST_HEADER, root / HOST_TEST_HEADER)
    if name in CONTROLS:
        return name.removeprefix('control-')
    program, rel, old, new = MUTANTS[name]
    text = (engine / rel).read_text(encoding='utf-8')
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f'{name}: target text occurs {count} times in {rel}')
    (engine / rel).write_text(text.replace(old, new, 1), encoding='utf-8')
    return program


def compile_program(program, root):
    if program == 'conformance':
        build('conformance.cpp', root / program, root / 'engine', sanitize=False)
        return
    source = root / HOST_TEST
    subprocess.run(
        ['g++', *FLAGS, '-UNDEBUG', '-I', str(root), '-I', str(root / 'engine'),
         '-I', str(root / 'engine' / 'runtime'), str(source), '-o', str(root / program)],
        check=True,
    )


def run_program(program, root, traces):
    if program == 'conformance':
        shutil.rmtree(root / 'scratch', ignore_errors=True)
        (root / 'scratch').mkdir()
        return run(root / program, traces, root / 'scratch')
    return subprocess.run([str(root / program)], timeout=600, check=False, capture_output=True, text=True)


def first_failure(result):
    lines = (result.stderr + '\n' + result.stdout).splitlines()
    found = [
        line for line in lines
        if 'MISMATCH' in line or 'FAIL' in line or 'hy4flash paged KV:' in line or 'what()' in line
    ]
    return found[0].strip() if found else f'exit {result.returncode}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', metavar='NAME')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--build-lock', default=None)
    options = parser.parse_args()
    names = options.names or list(MUTANTS)
    missed = []
    cache_parent = Path.home() / '.cache'
    cache_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='fv-hy41-mutants.', dir=cache_parent) as folder, \
         ThreadPoolExecutor(options.jobs) as pool:
        roots = {name: Path(folder) / name for name in (*CONTROLS, *names)}
        if options.build_lock:
            with open(options.build_lock, 'a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                programs = {name: write_tree(name, root) for name, root in roots.items()}
                list(pool.map(lambda name: compile_program(programs[name], roots[name]), roots))
        else:
            programs = {name: write_tree(name, root) for name, root in roots.items()}
            list(pool.map(lambda name: compile_program(programs[name], roots[name]), roots))
        traces = HERE / 'traces.itf.jsonl.gz'
        # Run binaries sequentially so async disk spill tests never contend on I/O under parallel load.
        for name, root in roots.items():
            # On a busy machine an admission wait can end too early. Only a failure that comes back is a result.
            for _ in range(BUSY_RUNS):
                result = run_program(programs[name], root, traces)
                if 'kv_pool_busy' not in first_failure(result):
                    break
            shutil.rmtree(root)
            failed = result.returncode != 0
            if name in CONTROLS and failed:
                print(f'{name} fails without a change: {first_failure(result)}', file=sys.stderr)
                return 2
            if name in CONTROLS:
                continue
            status = 'caught' if failed else 'MISSED'
            detail = first_failure(result) if failed else 'all checks pass'
            print(f'{status} {name}: {detail}', flush=True)
            if not failed:
                missed.append(name)
    print(f'\n{len(names) - len(missed)} of {len(names)} code mutants caught', flush=True)
    return 1 if missed else 0


if __name__ == '__main__':
    sys.exit(main())
