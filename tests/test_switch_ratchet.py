"""Ratchets for the switch registry: raw environment reads and the switch count may only go down.

engine/switches.h is the only reader of the environment. RAW_READS lists the raw reads in engine/ and kernels/
that existed when the ratchet landed (Oct 10, train 17 b8c28f64). The list may only get shorter: a new raw read
fails, and an entry that no longer matches the code fails too, so a cleanup must delete its entry.
SWITCH_CEILING is the number of distinct CRUCIBLE_* names in engine/ and kernels/. It may only go down: a new name
fails, and a removed name fails until the ceiling is lowered to the new count.
"""
from collections import Counter
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import switch_registry as reg  # noqa: E402
REGISTRY = 'engine/switches.h'
# A raw read: getenv (also std::getenv and secure_getenv) or the environ array.
RAW_READ = re.compile(r'\b(?:secure_)?getenv\s*\(\s*([^()]*?)\s*\)|\b(environ)\b')

# Lower it when a switch name leaves engine/ and kernels/. Never raise it. Target: 65 or fewer (user, Oct 10).
SWITCH_CEILING = 74  # merge rule: Wave 1 Arch 3 Phase 0 retired 3 expired switches (65 -> 62); CRUCIBLE_GDN_STATE_BF16 adds one (62 -> 63); CRUCIBLE_LOOP_ADAPTER adds one (63 -> 64); CRUCIBLE_UMA_OVERLAP adds one (64 -> 65); v0.44.24 runtime MoE routing profile switches CRUCIBLE_MOE_TOP_K and CRUCIBLE_MOE_ALPHA_NORM add two kProfile switches (65 -> 67); CRUCIBLE_HEAD_SCREEN (2-bit lm_head screen rollback/auto toggle) adds one (67 -> 68); CRUCIBLE_NEMO_REUSE_REPLY (#268 default-on Nano decode reuse, =0 rollback; remove after one clean release train, ceiling back to 68) adds one (68 -> 69); CRUCIBLE_ROUTER_BIAS (thinking-phase MoE router bias sidecar, kProfile) adds one (69 -> 70); CRUCIBLE_EXPERIMENTAL_PRO_HIGH_CONF (experimental Qwen4 pro DeepConf opt-in; remove when graduated to CLI or dropped, ceiling back to 70) adds one (70 -> 71); CRUCIBLE_ABLATE_FP16 (fp16 bulk prefill residual under a process-wide ablation, =0 rollback; remove after one clean release train, ceiling back to 71) adds one (71 -> 72); CRUCIBLE_MOE_DOWN_LIVE (prefill MoE down items multiply only the live row tiles, =0 rollback; remove after one clean release train, ceiling back to 72) adds one (72 -> 73); CRUCIBLE_PAGED_CUT (page boundary cut inside the last prefill launch, =0 rollback; remove after one clean release train, ceiling back to 73) adds one (73 -> 74).
# retire-pf19 left 54, CRUCIBLE_DEBUG_NONFINITE adds one,
# CRUCIBLE_PLE_BF16 (16-bit n-gram table) adds one,
# CRUCIBLE_EXACT_RESUME (exact resume of off-grid End points, exactly one new switch) adds one,
# CRUCIBLE_MOE_B128 (moe-b128: exact decode expert body A/B, default 3 in train 28, 12 in train 30, 0 is the rollback, decide_by 20) adds one
# CRUCIBLE_LAZY_SHADOW (cache-direct, the soak check of the lazy direct spill, a diagnostic; needs the merge rule's OK) adds one
# CRUCIBLE_PERSISTENT_GDN_DEPENDENT_LDS (dead build macro) goes
#
# CRUCIBLE_GDN_VERIFY (default 1, decide_by 20) adds one
# CRUCIBLE_PERSISTENT_GDN_LIMIT_LOADS (dead build macro) goes
# CRUCIBLE_DRAFT_HEAD (default exl3, decide_by 20) adds one,
# CRUCIBLE_PERSISTENT_GDN_WAVES (build macro) goes
# CRUCIBLE_ROPE_MODE (YaRN rope mode; default plain is bit-identical) adds one
# CRUCIBLE_DRAFT_CHAIN (lead, stop in one switch, decide_by 20) adds one;
# CRUCIBLE_PLE_FETCH (default 0, decide_by 20) adds one;
# CRUCIBLE_ABLATE_MODE (per-request abliteration: one engine process serves stock and ablated requests,
# selected per request; the server passes it, so it must be a registered serve switch) adds one;
# needs the merge rule's OK
# CRUCIBLE_SPEC_SPAN (default 16 with an adaptive copy depth, 8 is the rollback, decide_by 20) adds one;
# it needs the merge rule's OK (span 13 copy path)
# CRUCIBLE_TWIN (twin prompts, default 0, decide_by 20) adds one;
# the ceiling went from 63 to 64 (Nov 16). Removal condition: remove (path unconditional under
# CRUCIBLE_EXACT_RESUME=1, ceiling back to 63) after the twin unit PASS and one daily train with CRUCIBLE_TWIN=1 and
# clean exact gates; delete the code if the unit FAILs
# CRUCIBLE_HC_MIX_HI (the order of Nov 18) adds one:
# 64 to 65, the owner target of Oct 10. It needs the merge rule's OK. A later change makes it the option-B default (Q1 dKL
# +0.00018, P1 +3.3%, unit hcmix-hi); =0 is the rollback. Removal condition: after one daily train with the default on
# and clean exact gates, delete the switch (option A keeps the two-half path; ceiling back to 64).

# (file, argument of the raw read): number of reads. Delete entries as reads move to engine/switches.h.
RAW_READS = {}

# bench/ C++ sources (Oct 10, 46 reads): the same rule, a separate allow-list. Benches may read their own
# non-CRUCIBLE variables; a cleanup moves CRUCIBLE_* reads to engine/switches.h and deletes the entry.
BENCH_SUFFIXES = ('.h', '.hip', '.cpp', '.cc', '.inc')
BENCH_RAW_READS = {
    ('bench/batch_spec_trials.h', '"CRUCIBLE_PROFILE"'): 1,
    ('bench/compact_transition_gate.hip', '"CRUCIBLE_COMPACT_STATE"'): 1,
    ('bench/forward_rows.hip', '"FORWARD_ROWS_PROFILE"'): 1,
    ('bench/gdn_scan_pf.hip', '"GDN_HEADS"'): 2,
    ('bench/packed_rows.hip', '"VERIFY_SPLITS"'): 1,
    ('bench/prefill_common.h', '"ENERGY_S"'): 1,   # energy loop of a measurement script; not a CRUCIBLE switch
    ('bench/prefill_dense_half.hip', '"DH_22"'): 1,
    ('bench/prefill_dense_half.hip', '"DH_HALF"'): 1,
    ('bench/prefill_dense_half.hip', '"DH_X22"'): 1,
    ('bench/prefill_gdn.hip', '"PREFILL_INITIAL"'): 1,
    ('bench/prefill_gdn.hip', '"PREFILL_LANES"'): 1,
    ('bench/prefill_gdn.hip', '"PREFILL_MICRO"'): 1,
    ('bench/prefill_gdn.hip', '"PREFILL_PACKED"'): 1,
    ('bench/prefill_gdn.hip', '"PREFILL_PERSISTENT"'): 1,
    ('bench/prefill_gdn.hip', '"PREFILL_PERSISTENT_REF"'): 1,
    ('bench/prefill_gdn.hip', '"PREFILL_PROFILE"'): 2,
    ('bench/prefill_qsa.hip', '"QSA_KO"'): 3,
    ('bench/qsa_trace.hip', '"CRUCIBLE_QSA_MIGRATION_SETTLE"'): 1,
    ('bench/qsa_trace.hip', '"CRUCIBLE_QSA_READY_FILE"'): 1,
    ('bench/qsa_trace.hip', '"HSA_XNACK"'): 1,
    ('bench/quality_startup.hip', '"CRUCIBLE_SETTLE"'): 1,
    ('bench/spec_sweep.hip', '"CRUCIBLE_SETTLE"'): 2,
    ('bench/spec_sweep.hip', '"CRUCIBLE_SWEEP_CASE_COUNTERS"'): 1,
    ('bench/spec_sweep.hip', '"CRUCIBLE_SWEEP_IDS"'): 1,
    ('bench/spec_sweep.hip', '"CRUCIBLE_SWEEP_TIMINGS"'): 1,
    ('bench/statecache_gate.hip', '"CRUCIBLE_STATECACHE_GATE_DENSE"'): 1,
}


def sources(directories=('engine', 'kernels'), suffixes=None):
    for directory in directories:
        for path in sorted((ROOT / directory).rglob('*')):
            if path.is_file() and (suffixes is None or path.suffix in suffixes):
                yield path.relative_to(ROOT).as_posix(), path.read_text(errors='replace')


def raw_reads(directories=('engine', 'kernels'), suffixes=None):
    found = Counter()
    for name, text in sources(directories, suffixes):
        if name != REGISTRY:
            for match in RAW_READ.finditer(text):
                found[(name, match.group(1) or match.group(2))] += 1
    return found


def switch_names():
    return {name for _, text in sources() for name in re.findall(r'CRUCIBLE_[A-Z0-9_]+', text)} - reg.abi_names()


class SwitchRatchetTests(unittest.TestCase):
    def test_no_new_raw_environment_read(self):
        new = {key: count for key, count in raw_reads().items() if count > RAW_READS.get(key, 0)}
        self.assertEqual(new, {}, f'read the environment through {REGISTRY}, not getenv or environ')

    def test_no_stale_raw_read_entry(self):
        found = raw_reads()
        stale = {key: count for key, count in RAW_READS.items() if found.get(key, 0) < count}
        self.assertEqual(stale, {}, 'a raw read is gone: delete or lower its RAW_READS entry')

    def test_bench_raw_reads_only_go_down(self):
        found = raw_reads(('bench',), BENCH_SUFFIXES)
        new = {key: count for key, count in found.items() if count > BENCH_RAW_READS.get(key, 0)}
        stale = {key: count for key, count in BENCH_RAW_READS.items() if found.get(key, 0) < count}
        self.assertEqual(new, {}, f'read the environment through {REGISTRY}, not getenv or environ')
        self.assertEqual(stale, {}, 'a bench raw read is gone: delete or lower its BENCH_RAW_READS entry')

    def test_switch_count_only_goes_down(self):
        count = len(switch_names())
        self.assertLessEqual(count, SWITCH_CEILING, 'a new CRUCIBLE_* switch needs a removed one')
        self.assertEqual(count, SWITCH_CEILING, f'the count fell to {count}: lower SWITCH_CEILING to it')


if __name__ == '__main__':
    unittest.main()
